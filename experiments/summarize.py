"""Print the main numbers from the CSV files in results/."""

from common import RESULTS, read

import numpy as np

med = np.median


def random_instances():
    d = read("random_instances.csv")
    gain, uniform = (d[f"{r}_updates"] / d["greenkhorn_updates"] for r in ("gain", "uniform"))
    print(f"Random instances ({len(gain)}): median updates relative to Greenkhorn")
    for name, on in [(f"alpha = {a:g}", d["alpha"] == a) for a in (10, 1.5, 0.1)] \
            + [("all", d["alpha"] > 0)]:
        print(f"  {name:12s} uniform {med(uniform[on]):5.2f}   gain {med(gain[on]):5.2f}")
    print(f"  largest gain ratio {gain.max():.1f}")
    e = d["gain_error_over_tau"]
    q = d["gain_updates_quiescent"] / d["gain_updates"]
    print(f"  gain rule at its stop: error / tau median {med(e):.3f}, largest {e.max():.3f}; "
          f"{int(d['all_quiescent'].sum())} runs without active coordinates at the end")
    print(f"  updates until that stop / until the tolerance: median {med(q):.3f}, "
          f"largest {q.max():.3f}")
    f = d["linear_bound"] / d["gain_updates_quiescent"]
    print(f"  linear bound / updates: median {med(f):.3g}, range {f.min():.3g} to {f.max():.4g}")


def lower_bound():
    d = read("lower_bound.csv")
    print("Lower-bound instances: median updates relative to Greenkhorn")
    for N in np.unique(d["N"]):
        on = d["N"] == N
        base = d["updates"][on & (d["rule"] == "greenkhorn")][0]
        r = [med(d["updates"][on & (d["rule"] == k)]) / base for k in ("uniform", "gain", "all")]
        print(f"  N = {N:3.0f}  Greenkhorn {base:.0f}   uniform {r[0]:5.1f}   gain {r[1]:5.1f}   "
              f"all coordinates {r[2]:6.1f}")


def start_term():
    d = read("start_term.csv")
    f = d["updates"] / d["lower_bound"]
    print(f"Slow start ({len(f)} runs): updates / lower bound at least {f.min():.1f}")


def single_instances():
    d = read("trace_updates.csv")
    print("One instance with concentrated marginals: median updates "
          + ", ".join(f"{r} {med(d['updates'][d['rule'] == r]):.0f}"
                      for r in dict.fromkeys(d["rule"])))
    d = read("batches.csv")
    print("Same instance, rounds: " + ", ".join(
        f"{s} {d['round'][d['schedule'] == s].max():.0f}" for s in dict.fromkeys(d["schedule"])))


def images():
    d = read("images.csv")
    print("Images: median updates relative to Greenkhorn")
    for side in np.unique(d["side"]):
        for metric in np.unique(d["metric"][d["side"] == side]):
            on = (d["side"] == side) & (d["metric"] == metric)
            u, g = (med(d[f"{r}_updates"][on] / d["greenkhorn_updates"][on])
                    for r in ("uniform", "gain"))
            print(f"  {side:2.0f} x {side:2.0f} {metric:10s} uniform {u:5.1f}   gain {g:4.1f}"
                  f"   ({on.sum()} instances)")


def running_time():
    d = read("running_time.csv")
    key = [tuple(k) for k in np.column_stack([d[c] for c in ("n", "m", "epsilon", "alpha", "seed")])]
    t = {}
    for k, method, cores, s in zip(key, d["method"], d["cores"], d["time_s"]):
        t.setdefault((k, method, cores), []).append(s)
    t = {k: med(v) for k, v in t.items()}
    problems = list(dict.fromkeys(key))
    print(f"Running time on one core relative to Greenkhorn ({len(problems)} instances), median")
    for m in dict.fromkeys(d["method"]):
        if m != "greenkhorn":
            print(f"  {m:13s} {med([t[k, m, 1] / t[k, 'greenkhorn', 1] for k in problems]):.2f}")
    top = d["cores"].max()
    print(f"Speedup on {top:.0f} cores, median: " + ", ".join(
        f"{m} {med([t[k, m, 1] / t[k, m, top] for k in problems if (k, m, top) in t]):.1f}"
        for m in ("gain_side", "sinkhorn")))


if __name__ == "__main__":
    for part in (random_instances, lower_bound, start_term, single_instances, images,
                 running_time):
        try:
            part()
        except FileNotFoundError as err:
            print(f"{part.__name__}: {err.filename} is missing in {RESULTS}")
