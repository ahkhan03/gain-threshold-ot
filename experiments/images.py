"""Transport between images of digits, with the pixels as coordinates.

The 8 x 8 images come with scikit-learn. The MNIST images are read from an ``mnist.npz``
file with the arrays ``x_train`` and ``y_train`` (the file of the Keras data sets); give
its path with ``--mnist`` or leave the option out to run the 8 x 8 images only.
"""

from pathlib import Path

from common import arguments, parallel, write

import numpy as np

from gain_threshold_ot import Problem, grid_cost, image_marginal, solve_explicit

RULES = ("greenkhorn", "uniform", "gain")
TAU, SEED = 1e-6, 4242


def digits_pairs():
    """100 pairs of 8 x 8 images: ten pairs of labels, ten pairs of images each."""
    from sklearn.datasets import load_digits
    d = load_digits()
    rng = np.random.default_rng(SEED)
    labels = [(i, j) for i in range(10) for j in range(i + 1, 10)]
    of = [np.flatnonzero(d.target == k) for k in range(10)]
    pairs = []
    for q in rng.choice(len(labels), size=10, replace=False):
        i, j = labels[q]
        for _ in range(10):
            pairs.append((d.images[int(rng.choice(of[i]))], d.images[int(rng.choice(of[j]))]))
    return pairs


def mnist_pairs(path: Path, count: int, seed: int, side: int):
    x = np.load(path)["x_train"]
    index = np.random.default_rng(seed).choice(x.shape[0], size=2 * count, replace=False)
    f = 28 // side

    def image(k):
        return x[k] if f == 1 else x[k].reshape(side, f, side, f).mean(axis=(1, 3))
    return [(image(index[2 * k]), image(index[2 * k + 1])) for k in range(count)]


def run(pair_id, first, second, metric, epsilon):
    side = first.shape[0]
    a, b = image_marginal(first), image_marginal(second)
    problem = Problem(a, b, grid_cost(side, metric), epsilon)
    background = np.concatenate([a <= a.min() * (1 + 1e-9), b <= b.min() * (1 + 1e-9)])
    row = {"pair": pair_id, "side": side, "metric": metric, "epsilon": epsilon,
           "background_pixels": float(background.mean())}
    for k, rule in enumerate(RULES):
        count, _, error = solve_explicit(problem, rule, TAU, [22, pair_id, k])
        if error > TAU:
            raise RuntimeError(f"pair {pair_id}, {rule}: tolerance not reached")
        row[f"{rule}_updates"] = int(count.sum())
        row[f"{rule}_background_updates"] = float(count[background].sum() / count.sum())
    return row


if __name__ == "__main__":
    ap = arguments(__doc__)
    ap.add_argument("--mnist", type=Path, help="path of mnist.npz")
    args = ap.parse_args()
    groups = [(digits_pairs(), ("squared", "manhattan"))]
    if args.mnist:
        groups += [(mnist_pairs(args.mnist, 50, SEED + 1, 14), ("squared",)),
                   (mnist_pairs(args.mnist, 20, SEED + 2, 28), ("squared",))]
    specs, pair_id = [], 0
    for pairs, metrics in groups:
        for k, (first, second) in enumerate(pairs):
            if not args.quick or k < 3:
                specs += [(pair_id, first, second, metric, eps)
                          for metric in metrics for eps in (0.08, 0.16)]
            pair_id += 1
    specs.sort(key=lambda s: -s[1].size)  # the long runs first
    rows = sorted(parallel(run, specs, args.jobs),
                  key=lambda r: (r["pair"], r["metric"] != "squared", r["epsilon"]))
    write(rows, args.out / "images.csv")
