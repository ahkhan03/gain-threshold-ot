/* running_time.c: running time of six methods for entropic optimal transport.
 *
 * Every method repeats one exact update in logarithmic form,
 *     u_i <- log a_i - logsumexp_j(v_j - C_ij / eps),   and likewise for v_j,
 * from u = v = 0 until ||P 1 - a||_1 + ||P^T 1 - b||_1 <= 1e-6.
 *
 *   greenkhorn    the coordinate with the largest gain, one at a time
 *   sinkhorn      all rows, then all columns
 *   uniform_one   one active coordinate at a time, drawn at random; active when
 *                 |log(target / sum)| > log(1 + tau / 2)
 *   uniform_side  all active rows together, then all active columns together
 *   gain_one      as uniform_one, active when the gain exceeds the common level t*
 *   gain_side     as uniform_side, with the test of gain_one
 *
 * The methods share their code: sinkhorn and the two _side methods use the same
 * log-sum routines and OpenMP loops, greenkhorn and the two _one methods the same
 * routine that changes the sums after an update, and all methods the same test of
 * the tolerance. That test runs before every single update (greenkhorn, _one),
 * after every side (_side) and after every sweep (sinkhorn). Both activity tests
 * compare the log residual with a fixed interval, computed once before the run.
 *
 * The time includes everything: the interval and t*, the first sums, the
 * selection, the updates and the tests of the tolerance. Threads are started
 * before the clock.
 *
 * Usage: running_time <task file> <output file>
 * A line of the task file:  <method> <cores> <repetitions> <instance file>
 * Instance file, little-endian doubles:
 *     n, m, eps, alpha, seed, draw seed, a[n], b[m], C[n*m] (by rows)
 * Output: one JSON object per run and line.
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <time.h>
#include <sched.h>
#ifdef _OPENMP
#include <omp.h>
#endif

static const double TAU = 1e-6;
static const double LOG_TINY = -690.7755278982137; /* log(1e-300) */
static const double DYN_CAP = 500.0;               /* largest log residual that is updated */
static const long MAX_UPDATES = 5000000L;
static const int MAX_SWEEPS = 20000;                 /* largest number of sweeps */
static const long MAX_SIDES = 20000000L;

/* ------------------------------------------------------------------ types */

typedef struct {
    int n, m;
    double eps, alpha;
    long seed, draw_seed;
    double *a, *b, *C, *loga, *logb;
} Prob;

typedef struct {
    double *u, *v;      /* log potentials */
    double *lsr, *lsc;  /* LOG row/column marginal sums */
    double *scr, *scq;  /* scratch (n and m) */
    double *sr, *sc;    /* row/column sums exp(lsr), exp(lsc), set by marginal_error */
    int *act;           /* active coordinates (n + m + 1; row i, then n + column j) */
} State;

typedef enum { RULE_UNIFORM, RULE_GAIN } RuleKind;

/* Inactive interval [lo, hi] of the log residual, per row and per column. */
typedef struct {
    double *rlo, *rhi, *clo, *chi;
    double level;       /* theta (uniform) or t* (gain) */
} Rule;

typedef struct {
    double t_setup, t_init, t_res, t_sel, t_upd, t_test; /* seconds per section */
} TBrk;

typedef struct {
    double wall_s;
    long updates;
    long sides, sweeps;
    double marginal_error, max_abs_log_resid;
    int reached, valid;
    double level;
    const char *stop_reason;
    TBrk brk;
} RunOut;

/* ------------------------------------------------------------------ utils */

static double now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}

/* 1-minute load average, stored with every run. */
static double host_load1(void) {
    double a[3];
    if (getloadavg(a, 3) != 3) return -1.0;
    return a[0];
}

/* xoshiro256** PRNG (public domain; Blackman & Vigna 2018). */
static uint64_t rng_s[4];
static inline uint64_t rotl64(const uint64_t x, int k) {
    return (x << k) | (x >> (64 - k));
}
static uint64_t splitmix64(uint64_t *x) {
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
static void rng_seed(uint64_t seed) {
    for (int i = 0; i < 4; i++) rng_s[i] = splitmix64(&seed);
    if (!(rng_s[0] | rng_s[1] | rng_s[2] | rng_s[3])) rng_s[0] = 1;
}
static uint64_t rng_next(void) {
    const uint64_t result = rotl64(rng_s[1] * 5, 7) * 9;
    const uint64_t t = rng_s[1] << 17;
    rng_s[2] ^= rng_s[0];
    rng_s[3] ^= rng_s[1];
    rng_s[1] ^= rng_s[2];
    rng_s[0] ^= rng_s[3];
    rng_s[2] ^= t;
    rng_s[3] = rotl64(rng_s[3], 45);
    return result;
}
static uint64_t rng_below(uint64_t n) { return n ? rng_next() % n : 0; }

/* Gauge-stabilized logsumexp of v[j] - C[i][j]/eps over j (row i). */
static double lse_row(const Prob *p, const double *v, int i) {
    const double *row = p->C + (size_t)i * p->m;
    const double inv = 1.0 / p->eps;
    double mx = -INFINITY;
    for (int j = 0; j < p->m; j++) {
        double x = v[j] - row[j] * inv;
        if (x > mx) mx = x;
    }
    double s = 0.0;
    for (int j = 0; j < p->m; j++) s += exp(v[j] - row[j] * inv - mx);
    return mx + log(s);
}

/* Gauge-stabilized logsumexp of u[i] - C[i][j]/eps over i (column j). */
static double lse_col(const Prob *p, const double *u, int j) {
    const double inv = 1.0 / p->eps;
    double mx = -INFINITY;
    for (int i = 0; i < p->n; i++) {
        double x = u[i] - p->C[(size_t)i * p->m + j] * inv;
        if (x > mx) mx = x;
    }
    double s = 0.0;
    for (int i = 0; i < p->n; i++) s += exp(u[i] - p->C[(size_t)i * p->m + j] * inv - mx);
    return mx + log(s);
}

/* u = v = 0; lsr/lsc = logsumexp of -C/eps along each side. */
static void state_init(const Prob *p, State *st, int parallel) {
    memset(st->u, 0, sizeof(double) * (size_t)p->n);
    memset(st->v, 0, sizeof(double) * (size_t)p->m);
    if (parallel) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int i = 0; i < p->n; i++) st->lsr[i] = lse_row(p, st->v, i);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int j = 0; j < p->m; j++) st->lsc[j] = lse_col(p, st->u, j);
    } else {
        for (int i = 0; i < p->n; i++) st->lsr[i] = lse_row(p, st->v, i);
        for (int j = 0; j < p->m; j++) st->lsc[j] = lse_col(p, st->u, j);
    }
}

/* The test of the tolerance: total l1 error of the marginals from the held log sums.
 * Leaves the sums themselves in st->sr, st->sc. Returns INFINITY and
 * sets *ok=0 if a log marginal sum exceeds the safe exp range (never expected
 * with these stabilized sums). */
static double marginal_error(const Prob *p, State *st, int *ok) {
    double e = 0.0;
    *ok = 1;
    for (int i = 0; i < p->n; i++) {
        double x = st->lsr[i];
        if (x > 700.0 || !isfinite(x)) { *ok = 0; return INFINITY; }
        st->sr[i] = exp(x);
        e += fabs(st->sr[i] - p->a[i]);
    }
    for (int j = 0; j < p->m; j++) {
        double x = st->lsc[j];
        if (x > 700.0 || !isfinite(x)) { *ok = 0; return INFINITY; }
        st->sc[j] = exp(x);
        e += fabs(st->sc[j] - p->b[j]);
    }
    return e;
}

/* Change the log sums of the other side after the update of one coordinate:
 * l += log((1-w) + w*e^r), where w = P_ij / s is the share of the updated row or
 * column in the sum s. */
static void update_after_row(const Prob *p, State *st, int idx, double uold, double r) {
    const double er = exp(r);
    const double inv = 1.0 / p->eps;
    const double *row = p->C + (size_t)idx * p->m;
    for (int j = 0; j < p->m; j++) {
        double x = uold + st->v[j] - row[j] * inv - st->lsc[j];
        double w = (x < -745.0) ? 0.0 : exp(x);
        if (w > 1.0) w = 1.0;
        double term = (1.0 - w) + w * er;
        st->lsc[j] += (term > 0.0) ? log(term) : (LOG_TINY - st->lsc[j]);
    }
}
static void update_after_col(const Prob *p, State *st, int idx, double vold, double r) {
    const double er = exp(r);
    const double inv = 1.0 / p->eps;
    for (int i = 0; i < p->n; i++) {
        double x = st->u[i] + vold - p->C[(size_t)i * p->m + idx] * inv - st->lsr[i];
        double w = (x < -745.0) ? 0.0 : exp(x);
        if (w > 1.0) w = 1.0;
        double term = (1.0 - w) + w * er;
        st->lsr[i] += (term > 0.0) ? log(term) : (LOG_TINY - st->lsr[i]);
    }
}

/* ------------------------------------------------------- activity rules */

/* phi(d) = e^d - 1 - d >= 0; Taylor series for |d| < 0.5, where the difference
 * expm1(d) - d cancels. */
static double phi(double d) {
    if (fabs(d) >= 0.5) return expm1(d) - d;
    static const double c[17] = { /* 1/2!, 1/3!, ..., 1/18! */
        1.0 / 2, 1.0 / 6, 1.0 / 24, 1.0 / 120, 1.0 / 720, 1.0 / 5040, 1.0 / 40320,
        1.0 / 362880, 1.0 / 3628800, 1.0 / 39916800, 1.0 / 479001600,
        1.0 / 6227020800.0, 1.0 / 87178291200.0, 1.0 / 1307674368000.0,
        1.0 / 20922789888000.0, 1.0 / 355687428096000.0, 1.0 / 6402373705728000.0 };
    double t = 0.0;
    for (int k = 16; k >= 0; k--) t = t * d + c[k];
    return d * d * t;
}

/* Positive roots of phi(y) = s and of phi(-y) = s. Both functions are convex
 * and increasing in y > 0, so Newton from an upper bound decreases to the root.
 * Bounds: e^y - 1 <= s + sqrt(s^2 + 2s), and phi(-y) >= y^2/(2 + y). */
static double root_above(double s) {
    double y = log1p(s + sqrt(s) * sqrt(s + 2.0));
    for (int it = 0; it < 100; it++) {
        double step = (phi(y) - s) / expm1(y);
        if (!(step > 0.0)) break;
        y -= step;
        if (step <= 1e-15 * y) break;
    }
    return y;
}
static double root_below(double s) {
    double y = 0.5 * (s + sqrt(s) * sqrt(s + 8.0));
    for (int it = 0; it < 100; it++) {
        double step = (phi(-y) - s) / -expm1(-y);
        if (!(step > 0.0)) break;
        y -= step;
        if (step <= 1e-15 * y) break;
    }
    return y;
}

/* t*: root of F(t) = sum_k psi^{-1}_{p_k}(t) - tau, psi^{-1}_p(t) = p expm1(y),
 * phi(y) = t/p. F is concave and increasing, so Newton from the lower bound
 * tau^2 / (2 S^2 + 4 N tau), S = sum_k sqrt(p_k), increases to the root and
 * stays on the side sum <= tau. d psi^{-1}/dt = 1/(1 - e^{-y}). */
static double gain_level(const Prob *p) {
    double S = 0.0;
    for (int i = 0; i < p->n; i++) S += sqrt(p->a[i]);
    for (int j = 0; j < p->m; j++) S += sqrt(p->b[j]);
    double t = TAU * TAU / (2.0 * S * S + 4.0 * (p->n + p->m) * TAU);
    for (int it = 0; it < 100; it++) {
        double sum = 0.0, der = 0.0;
        for (int k = 0; k < p->n + p->m; k++) {
            double q = k < p->n ? p->a[k] : p->b[k - p->n];
            double y = root_above(t / q);
            sum += q * expm1(y);
            der += -1.0 / expm1(-y);
        }
        double step = (TAU - sum) / der;
        if (!(step > 0.0)) break;
        t += step;
        if (step <= 1e-15 * t) break;
    }
    return t;
}

static void rule_setup(const Prob *p, RuleKind kind, Rule *ru) {
    if (kind == RULE_UNIFORM) {
        double theta = log(1.0 + TAU / 2.0); /* the largest certified threshold */
        ru->level = theta;
        for (int i = 0; i < p->n; i++) { ru->rlo[i] = -theta; ru->rhi[i] = theta; }
        for (int j = 0; j < p->m; j++) { ru->clo[j] = -theta; ru->chi[j] = theta; }
        return;
    }
    double t = gain_level(p);
    ru->level = t;
    for (int i = 0; i < p->n; i++) {
        ru->rlo[i] = -root_above(t / p->a[i]);
        ru->rhi[i] = root_below(t / p->a[i]);
    }
    for (int j = 0; j < p->m; j++) {
        ru->clo[j] = -root_above(t / p->b[j]);
        ru->chi[j] = root_below(t / p->b[j]);
    }
}

/* The activity test of both rules. */
static inline int is_active(double r, double lo, double hi) {
    return r < lo || r > hi;
}

/* Largest |log residual| of the held log sums; called after the clock stops. */
static double max_abs_resid(const Prob *p, const State *st) {
    double mx = 0.0;
    for (int i = 0; i < p->n; i++)
        mx = fmax(mx, fabs(p->loga[i] - fmax(st->lsr[i], LOG_TINY)));
    for (int j = 0; j < p->m; j++)
        mx = fmax(mx, fabs(p->logb[j] - fmax(st->lsc[j], LOG_TINY)));
    return mx;
}

/* ---------------------------------------------------------------- methods */

/* Greenkhorn: the largest gain over all n+m coordinates. The sums come from the
 * test of the tolerance and the target masses are exponentiated once per run, so
 * the selection computes no exponential. */
static RunOut run_greenkhorn(Prob *p, State *st) {
    RunOut o;
    memset(&o, 0, sizeof o);
    double t0 = now_ns(), t1 = now_ns();
    state_init(p, st, 0);
    /* target masses, once per run */
    for (int i = 0; i < p->n; i++) st->scr[i] = exp(fmax(p->loga[i], LOG_TINY));
    for (int j = 0; j < p->m; j++) st->scq[j] = exp(fmax(p->logb[j], LOG_TINY));
    o.brk.t_init = (now_ns() - t1) * 1e-9;
    const double *la = p->loga, *lb = p->logb;
    long updates = 0;
    int invalid = 0;
    for (long ev = 0; ev < MAX_UPDATES; ev++) {
        t1 = now_ns();
        int ok;
        double err = marginal_error(p, st, &ok);
        double t2b = now_ns();
        o.brk.t_test += (t2b - t1) * 1e-9;
        if (!ok) { invalid = 1; break; }
        if (err <= TAU) break;
        t1 = now_ns();
        double best = -INFINITY;
        int crow = 1, idx = 0;
        for (int i = 0; i < p->n; i++) {
            double ls = fmax(st->lsr[i], LOG_TINY), lp = fmax(la[i], LOG_TINY);
            double rho = st->sr[i] - st->scr[i] + st->scr[i] * (lp - ls);
            if (rho > best) { best = rho; crow = 1; idx = i; }
        }
        for (int j = 0; j < p->m; j++) {
            double ls = fmax(st->lsc[j], LOG_TINY), lp = fmax(lb[j], LOG_TINY);
            double rho = st->sc[j] - st->scq[j] + st->scq[j] * (lp - ls);
            if (rho > best) { best = rho; crow = 0; idx = j; }
        }
        double t3 = now_ns();
        o.brk.t_sel += (t3 - t1) * 1e-9;
        t1 = now_ns();
        if (crow) {
            double r = la[idx] - fmax(st->lsr[idx], LOG_TINY);
            if (fabs(r) > DYN_CAP) { invalid = 1; break; }
            double uold = st->u[idx];
            st->u[idx] += r;
            st->lsr[idx] = la[idx];
            update_after_row(p, st, idx, uold, r);
        } else {
            double r = lb[idx] - fmax(st->lsc[idx], LOG_TINY);
            if (fabs(r) > DYN_CAP) { invalid = 1; break; }
            double vold = st->v[idx];
            st->v[idx] += r;
            st->lsc[idx] = lb[idx];
            update_after_col(p, st, idx, vold, r);
        }
        updates++;
        o.brk.t_upd += (now_ns() - t1) * 1e-9;
    }
    int ok;
    double err = marginal_error(p, st, &ok);
    o.wall_s = (now_ns() - t0) * 1e-9;
    o.updates = updates;
    o.marginal_error = err;
    o.max_abs_log_resid = max_abs_resid(p, st);
    o.reached = err <= TAU && ok;
    o.valid = !invalid && ok && isfinite(err);
    o.stop_reason = invalid ? "range" : (updates >= MAX_UPDATES ? "max_updates" : "tolerance");
    return o;
}

/* Sinkhorn sweeps (all rows, then all columns), OpenMP over each side.
 * A sweep ends with exact column sums; the row log-sums u + logsumexp(v - C/eps)
 * that the next sweep needs give its marginal error. They are computed once,
 * tested, and used for the next row update only if the test fails, so the
 * returned (u, v) is the tested state. */
static RunOut run_sinkhorn(Prob *p, State *st, double tol) {
    RunOut o;
    memset(&o, 0, sizeof o);
    double t0 = now_ns(), t1 = now_ns();
    memset(st->u, 0, sizeof(double) * (size_t)p->n);
    memset(st->v, 0, sizeof(double) * (size_t)p->m);
    memcpy(st->lsc, p->logb, sizeof(double) * (size_t)p->m);
    o.brk.t_init = (now_ns() - t1) * 1e-9;
    long it = 0;
    int invalid = 0;
    double err = INFINITY;
    for (;;) {
        t1 = now_ns();
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int i = 0; i < p->n; i++) st->lsr[i] = st->u[i] + lse_row(p, st->v, i);
        double t2 = now_ns();
        o.brk.t_upd += (t2 - t1) * 1e-9;
        if (it > 0) { /* the start has no exact column sums and is not tested */
            int ok;
            err = marginal_error(p, st, &ok);
            o.brk.t_test += (now_ns() - t2) * 1e-9;
            if (!ok) { invalid = 1; break; }
            if (err <= tol) break;
        }
        if (it >= MAX_SWEEPS) break;
        t1 = now_ns();
        for (int i = 0; i < p->n; i++) st->u[i] += p->loga[i] - st->lsr[i];
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int j = 0; j < p->m; j++) st->v[j] = p->logb[j] - lse_col(p, st->u, j);
        o.brk.t_upd += (now_ns() - t1) * 1e-9;
        it++;
    }
    o.wall_s = (now_ns() - t0) * 1e-9;
    o.sweeps = it;
    o.updates = it * (long)(p->n + p->m); /* coordinate projections performed */
    o.marginal_error = err;
    o.max_abs_log_resid = max_abs_resid(p, st);
    o.reached = err <= tol;
    o.valid = !invalid && isfinite(err);
    o.stop_reason = invalid ? "range" : (err <= tol ? "tolerance" : "max_sweeps");
    return o;
}

/* Local rule (uniform or gain), one active coordinate per update, drawn uniformly.
 * The test of a coordinate uses its own sum only; a serial program finds the active
 * coordinates by a scan. */
static RunOut run_one(Prob *p, State *st, RuleKind kind,
                         Rule *ru) {
    RunOut o;
    memset(&o, 0, sizeof o);
    double t0 = now_ns(), t1 = now_ns();
    rule_setup(p, kind, ru);
    o.brk.t_setup = (now_ns() - t1) * 1e-9;
    o.level = ru->level;
    const double *rlo = ru->rlo, *rhi = ru->rhi, *clo = ru->clo, *chi = ru->chi;
    t1 = now_ns();
    state_init(p, st, 0);
    o.brk.t_init = (now_ns() - t1) * 1e-9;
    const double *la = p->loga, *lb = p->logb;
    long updates = 0;
    int invalid = 0, quiescent = 0;
    for (long ev = 0; ev < MAX_UPDATES; ev++) {
        t1 = now_ns();
        int ok;
        double err = marginal_error(p, st, &ok);
        double t2b = now_ns();
        o.brk.t_test += (t2b - t1) * 1e-9;
        if (!ok) { invalid = 1; break; }
        if (err <= TAU) break;
        t1 = now_ns();
        /* one scan lists the active coordinates, rows first; then the draw */
        long count = 0;
        for (int i = 0; i < p->n; i++) {
            double r = la[i] - fmax(st->lsr[i], LOG_TINY);
            st->act[count] = i;
            count += is_active(r, rlo[i], rhi[i]);
        }
        for (int j = 0; j < p->m; j++) {
            double r = lb[j] - fmax(st->lsc[j], LOG_TINY);
            st->act[count] = p->n + j;
            count += is_active(r, clo[j], chi[j]);
        }
        if (count == 0) { /* no active coordinate: certified stop */
            quiescent = 1;
            o.brk.t_sel += (now_ns() - t1) * 1e-9;
            break;
        }
        int idx = st->act[rng_below((uint64_t)count)];
        int crow = idx < p->n;
        if (!crow) idx -= p->n;
        double t3 = now_ns();
        o.brk.t_sel += (t3 - t1) * 1e-9;
        t1 = now_ns();
        if (crow) {
            double r = la[idx] - fmax(st->lsr[idx], LOG_TINY);
            if (fabs(r) > DYN_CAP) { invalid = 1; break; }
            double uold = st->u[idx];
            st->u[idx] += r;
            st->lsr[idx] = la[idx];
            update_after_row(p, st, idx, uold, r);
        } else {
            double r = lb[idx] - fmax(st->lsc[idx], LOG_TINY);
            if (fabs(r) > DYN_CAP) { invalid = 1; break; }
            double vold = st->v[idx];
            st->v[idx] += r;
            st->lsc[idx] = lb[idx];
            update_after_col(p, st, idx, vold, r);
        }
        updates++;
        o.brk.t_upd += (now_ns() - t1) * 1e-9;
    }
    int ok;
    double err = marginal_error(p, st, &ok);
    o.wall_s = (now_ns() - t0) * 1e-9;
    o.updates = updates;
    o.marginal_error = err;
    o.max_abs_log_resid = max_abs_resid(p, st);
    o.reached = err <= TAU && ok;
    o.valid = !invalid && ok && isfinite(err);
    o.stop_reason = invalid ? "range"
                  : (quiescent ? "no_active_coordinate"
                  : (updates >= MAX_UPDATES ? "max_updates" : "tolerance"));
    return o;
}

/* Local rule with updates of one side: all active rows together, then all active
 * columns together. The updates of rows do not depend on each other, because the
 * sum of a row depends on its own potential and on v only. */
static RunOut run_side(Prob *p, State *st, RuleKind kind, Rule *ru) {
    RunOut o;
    memset(&o, 0, sizeof o);
    double t0 = now_ns(), t1 = now_ns();
    rule_setup(p, kind, ru);
    o.brk.t_setup = (now_ns() - t1) * 1e-9;
    o.level = ru->level;
    const double *rlo = ru->rlo, *rhi = ru->rhi, *clo = ru->clo, *chi = ru->chi;
    t1 = now_ns();
    memset(st->u, 0, sizeof(double) * (size_t)p->n);
    memset(st->v, 0, sizeof(double) * (size_t)p->m);
    o.brk.t_init = (now_ns() - t1) * 1e-9;
    const double *la = p->loga, *lb = p->logb;
    long updates = 0;
    long sides = 0;
    int invalid = 0, quiescent = 0;
    double err = INFINITY;
    for (long ph = 0; ph < MAX_SIDES; ph++) {
        sides++;
        /* ---- rows ---- */
        t1 = now_ns();
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int i = 0; i < p->n; i++) {
            /* later the column step has left these sums in lsr */
            if (ph == 0) st->lsr[i] = st->u[i] + lse_row(p, st->v, i);
            st->scr[i] = la[i] - st->lsr[i];
        }
        double t2 = now_ns();
        o.brk.t_res += (t2 - t1) * 1e-9;
        t1 = now_ns();
        long nf = 0;
        for (int i = 0; i < p->n; i++) {
            double r = st->scr[i];
            if (is_active(r, rlo[i], rhi[i])) {
                if (fabs(r) > DYN_CAP) invalid = 1;
                st->u[i] += r;
                nf++;
            }
        }
        if (invalid) break;
        double t3 = now_ns();
        o.brk.t_sel += (t3 - t1) * 1e-9;
        t1 = now_ns();
        /* column log-sums with the NEW u: lsc_j = v_j + logsumexp_i(u_i - C_ij/eps) */
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int j = 0; j < p->m; j++) st->lsc[j] = st->v[j] + lse_col(p, st->u, j);
        /* an updated row has its target sum; the others keep theirs */
        for (int i = 0; i < p->n; i++)
            if (is_active(st->scr[i], rlo[i], rhi[i])) st->lsr[i] = la[i];
        double t4 = now_ns();
        o.brk.t_upd += (t4 - t1) * 1e-9;
        t1 = now_ns();
        int ok;
        err = marginal_error(p, st, &ok);
        double t5 = now_ns();
        o.brk.t_test += (t5 - t1) * 1e-9;
        if (!ok || !isfinite(err)) { invalid = 1; break; }
        updates += nf;
        if (err <= TAU) break;
        /* ---- columns ---- */
        t1 = now_ns();
        for (int j = 0; j < p->m; j++) {
            double r = lb[j] - st->lsc[j];
            st->scq[j] = r;
        }
        t2 = now_ns();
        o.brk.t_res += (t2 - t1) * 1e-9;
        t1 = now_ns();
        long nc = 0;
        for (int j = 0; j < p->m; j++) {
            double r = st->scq[j];
            if (is_active(r, clo[j], chi[j])) {
                if (fabs(r) > DYN_CAP) invalid = 1;
                st->v[j] += r;
                nc++;
            }
        }
        if (invalid) break;
        double t3b = now_ns();
        o.brk.t_sel += (t3b - t1) * 1e-9;
        t1 = now_ns();
        /* row log-sums with the NEW v: lsr_i = u_i + logsumexp_j(v_j - C_ij/eps) */
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int i = 0; i < p->n; i++) st->lsr[i] = st->u[i] + lse_row(p, st->v, i);
        /* an updated column has its target sum; the others keep theirs */
        for (int j = 0; j < p->m; j++)
            if (is_active(st->scq[j], clo[j], chi[j])) st->lsc[j] = lb[j];
        t4 = now_ns();
        o.brk.t_upd += (t4 - t1) * 1e-9;
        t1 = now_ns();
        err = marginal_error(p, st, &ok);
        t5 = now_ns();
        o.brk.t_test += (t5 - t1) * 1e-9;
        if (!ok || !isfinite(err)) { invalid = 1; break; }
        updates += nc;
        if (err <= TAU) break;
        if (nf == 0 && nc == 0) { quiescent = 1; break; }
        /* gauge rebalancing: (u, v) -> (u - c, v + c) leaves the plan and every
         * marginal sum invariant and keeps the raw potentials bounded so no
         * exp() argument can overflow. c = (max u + min u)/2. */
        {
            double umn = INFINITY, umx = -INFINITY;
            for (int i = 0; i < p->n; i++) {
                if (st->u[i] < umn) umn = st->u[i];
                if (st->u[i] > umx) umx = st->u[i];
            }
            double c = 0.5 * (umn + umx);
            for (int i = 0; i < p->n; i++) st->u[i] -= c;
            for (int j = 0; j < p->m; j++) st->v[j] += c;
        }
    }
    o.wall_s = (now_ns() - t0) * 1e-9;
    o.updates = updates;
    o.sides = sides;
    o.marginal_error = err;
    o.max_abs_log_resid = max_abs_resid(p, st);
    o.reached = err <= TAU;
    o.valid = !invalid && isfinite(err);
    o.stop_reason = invalid ? "range"
                  : (quiescent ? "no_active_coordinate"
                  : (sides >= MAX_SIDES ? "max_sides" : "tolerance"));
    return o;
}

/* ---------------------------------------------------------------- I/O ---- */

static Prob *prob_load(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); exit(2); }
    double hdr[6];
    if (fread(hdr, sizeof(double), 6, f) != 6) { fprintf(stderr, "short header %s\n", path); exit(2); }
    Prob *p = calloc(1, sizeof(Prob));
    p->n = (int)hdr[0]; p->m = (int)hdr[1];
    p->eps = hdr[2]; p->alpha = hdr[3];
    p->seed = (long)hdr[4]; p->draw_seed = (long)hdr[5];
    p->a = malloc(sizeof(double) * (size_t)p->n);
    p->b = malloc(sizeof(double) * (size_t)p->m);
    p->C = malloc(sizeof(double) * (size_t)p->n * p->m);
    p->loga = malloc(sizeof(double) * (size_t)p->n);
    p->logb = malloc(sizeof(double) * (size_t)p->m);
    if (fread(p->a, sizeof(double), (size_t)p->n, f) != (size_t)p->n ||
        fread(p->b, sizeof(double), (size_t)p->m, f) != (size_t)p->m ||
        fread(p->C, sizeof(double), (size_t)p->n * p->m, f) != (size_t)p->n * p->m) {
        fprintf(stderr, "short data %s\n", path);
        exit(2);
    }
    for (int i = 0; i < p->n; i++) p->loga[i] = log(p->a[i]);
    for (int j = 0; j < p->m; j++) p->logb[j] = log(p->b[j]);
    fclose(f);
    return p;
}

/* Print a double as a strict JSON number: NaN -> 0.0 (the flag
 * "valid" tells), +/-inf -> +/-1e999 (read as inf). */
static void jdbl(FILE *f, double x) {
    if (isnan(x)) fputs("0.0", f);
    else if (x == INFINITY) fputs("1e999", f);
    else if (x == -INFINITY) fputs("-1e999", f);
    else fprintf(f, "%.17g", x);
}

static void emit_run(FILE *out, const char *method, int cores, int rep, const Prob *p,
                     const RunOut *o, int threads, const int *cpus) {
    fprintf(out, "{\"method\":\"%s\",\"cores\":%d,\"repetition\":%d,\"n\":%d,\"m\":%d,"
                 "\"eps\":%.17g,\"alpha\":%.17g,\"seed\":%ld,",
            method, cores, rep, p->n, p->m, p->eps, p->alpha, p->seed);
    fprintf(out, "\"time_s\":%.17g,\"updates\":%ld,\"sides\":%ld,\"sweeps\":%ld,"
                 "\"marginal_error\":", o->wall_s, o->updates, o->sides, o->sweeps);
    jdbl(out, o->marginal_error);
    fprintf(out, ",\"reached\":%d,\"valid\":%d,\"stop\":\"%s\",\"level\":%.17g,",
            o->reached, o->valid, o->stop_reason, o->level);
    fprintf(out, "\"init_s\":%.17g,\"residual_s\":%.17g,\"select_s\":%.17g,"
                 "\"update_s\":%.17g,\"test_s\":%.17g,\"setup_s\":%.17g,"
                 "\"load\":%.6f,\"cpus\":[",
            o->brk.t_init, o->brk.t_res, o->brk.t_sel, o->brk.t_upd, o->brk.t_test,
            o->brk.t_setup, host_load1());
    for (int k = 0; k < threads; k++) fprintf(out, "%s%d", k ? "," : "", cpus[k]);
    fprintf(out, "]}\n");
}

/* ------------------------------------------------------------------ main */

static State state_alloc(const Prob *p) {
    State st;
    st.u = calloc((size_t)p->n, sizeof(double));
    st.v = calloc((size_t)p->m, sizeof(double));
    st.lsr = calloc((size_t)p->n, sizeof(double));
    st.lsc = calloc((size_t)p->m, sizeof(double));
    st.scr = calloc((size_t)p->n, sizeof(double));
    st.scq = calloc((size_t)p->m, sizeof(double));
    st.sr = calloc((size_t)p->n, sizeof(double));
    st.sc = calloc((size_t)p->m, sizeof(double));
    st.act = calloc((size_t)p->n + (size_t)p->m + 1, sizeof(int));
    return st;
}
static void state_free(State *st) {
    free(st->u); free(st->v); free(st->lsr); free(st->lsc); free(st->scr); free(st->scq);
    free(st->sr); free(st->sc); free(st->act);
}
static Rule rule_alloc(const Prob *p) {
    Rule ru;
    ru.rlo = calloc((size_t)p->n, sizeof(double));
    ru.rhi = calloc((size_t)p->n, sizeof(double));
    ru.clo = calloc((size_t)p->m, sizeof(double));
    ru.chi = calloc((size_t)p->m, sizeof(double));
    ru.level = 0.0;
    return ru;
}
static void rule_free(Rule *ru) {
    free(ru->rlo); free(ru->rhi); free(ru->clo); free(ru->chi);
}
static void prob_free(Prob *p) {
    free(p->a); free(p->b); free(p->C); free(p->loga); free(p->logb); free(p);
}

#define MAX_THREADS 1024

/* Start the thread team and record the CPU of every thread (untimed). */
static void warm_threads(int *cpus) {
    cpus[0] = sched_getcpu();
#ifdef _OPENMP
#pragma omp parallel
    {
        int id = omp_get_thread_num();
        if (id < MAX_THREADS) cpus[id] = sched_getcpu();
    }
#endif
}

static RunOut run_method(const char *method, Prob *p, State *st, Rule *ru) {
    if (strcmp(method, "greenkhorn") == 0) return run_greenkhorn(p, st);
    if (strcmp(method, "sinkhorn") == 0) return run_sinkhorn(p, st, TAU);
    if (strcmp(method, "uniform_one") == 0) return run_one(p, st, RULE_UNIFORM, ru);
    if (strcmp(method, "uniform_side") == 0) return run_side(p, st, RULE_UNIFORM, ru);
    if (strcmp(method, "gain_one") == 0) return run_one(p, st, RULE_GAIN, ru);
    if (strcmp(method, "gain_side") == 0) return run_side(p, st, RULE_GAIN, ru);
    fprintf(stderr, "unknown method %s\n", method);
    exit(2);
}

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: running_time <task file> <output file>\n");
        return 2;
    }
    FILE *tasks = fopen(argv[1], "r");
    if (!tasks) { perror(argv[1]); return 2; }
    FILE *out = fopen(argv[2], "w");
    if (!out) { perror(argv[2]); return 2; }

    char method[64], path[2048];
    int cores, reps;
    while (fscanf(tasks, "%63s %d %d %2047s", method, &cores, &reps, path) == 4) {
        if (cores < 1 || cores > MAX_THREADS) { fprintf(stderr, "bad number of cores\n"); return 2; }
        int threads = 1;
#ifdef _OPENMP
        omp_set_num_threads(cores);
        threads = omp_get_max_threads();
#endif
        Prob *p = prob_load(path);
        State st = state_alloc(p);
        Rule ru = rule_alloc(p);
        int cpus[MAX_THREADS];
        for (int rep = 0; rep < reps; rep++) {
            rng_seed((uint64_t)(unsigned long)p->draw_seed); /* the same draws every time */
            warm_threads(cpus);
            RunOut o = run_method(method, p, &st, &ru);
            emit_run(out, method, cores, rep, p, &o, threads, cpus);
        }
        state_free(&st);
        rule_free(&ru);
        prob_free(p);
    }
    fclose(tasks);
    fclose(out);
    return 0;
}
