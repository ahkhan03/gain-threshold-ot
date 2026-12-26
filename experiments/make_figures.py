"""Plot the CSV files in results/ into figures/."""

from common import RESULTS, read

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = RESULTS.parent / "figures"
COLOR = {"greenkhorn": "black", "gain": "tab:blue", "uniform": "tab:orange", "all": "tab:green"}


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def panel(xlabel, ylabel, **kw):
    fig, ax = plt.subplots(figsize=(4, 3.4))
    ax.set(xlabel=xlabel, ylabel=ylabel, **kw)
    return fig, ax


def random_instances():
    d = read("random_instances.csv")
    r = {k: d[f"{k}_updates"] / d["greenkhorn_updates"] for k in ("gain", "uniform")}
    fig, ax = panel("uniform rule", "gain-threshold rule", xscale="log", yscale="log",
                    title="updates relative to Greenkhorn")
    for a in (10, 1.5, 0.1):
        on = d["alpha"] == a
        ax.plot(r["uniform"][on], r["gain"][on], ".", ms=4, label=rf"$\alpha={a:g}$")
    ax.plot([1.5, 20], [1.5, 20], "--", color="grey", lw=1)
    ax.legend()
    save(fig, "random_instances")

    fig, ax = panel("linear bound", "updates of the gain-threshold rule", xscale="log",
                    yscale="log")
    ax.scatter(d["linear_bound"], d["gain_updates_quiescent"], s=5, c=np.log10(d["alpha"]))
    save(fig, "linear_bound")


def lower_bound():
    d = read("lower_bound.csv")
    N = np.unique(d["N"])
    fig, ax = panel("N", "updates relative to Greenkhorn", xscale="log", yscale="log",
                    title="lower-bound instances")
    for rule in ("uniform", "gain", "all"):
        y = [np.median(d["updates"][(d["N"] == k) & (d["rule"] == rule)])
             / d["updates"][(d["N"] == k) & (d["rule"] == "greenkhorn")][0] for k in N]
        ax.plot(N, y, "o-", color=COLOR[rule], label=rule, mfc="none")
    ax.plot(N, (N - 18) / 20, "--", color="grey", label="(N - 18)/20")
    ax.legend()
    save(fig, "lower_bound")


def single_instances():
    d = read("update_order.csv")
    fig, axes = plt.subplots(1, 3, figsize=(10, 3), sharey=True)
    for ax, rule in zip(axes, ("greenkhorn", "gain", "uniform")):
        on = d["rule"] == rule
        ax.plot(d["update"][on], d["coordinate"][on], ".", ms=2, color=COLOR[rule])
        ax.set(title=f"{rule}: {on.sum()} updates", xlabel="update")
    axes[0].set_ylabel("coordinate")
    save(fig, "update_order")

    d = read("dual_gap.csv")
    fig, ax = panel("updates", "dual gap", yscale="log")
    for rule in dict.fromkeys(d["rule"]):
        for s in np.unique(d["seed"][d["rule"] == rule]):
            on = (d["rule"] == rule) & (d["seed"] == s)
            ax.plot(d["updates"][on], d["dual_gap"][on], color=COLOR[rule], lw=0.7,
                    label=rule if s == 0 else None)
    ax.legend()
    save(fig, "dual_gap")

    d = read("batches.csv")
    fig, ax = panel("rounds", "marginal error", xscale="log", yscale="log")
    for name in dict.fromkeys(d["schedule"]):
        on = (d["schedule"] == name) & (d["round"] > 0)
        ax.plot(d["round"][on], d["error"][on], label=name)
    ax.legend()
    save(fig, "batches")


def start_term():
    d = read("start_term.csv")
    fig, ax = panel("starting range", r"updates $\times\ \lambda$", yscale="log")
    for rule in dict.fromkeys(d["rule"]):
        on = d["rule"] == rule
        ax.plot(d["start_range"][on], (d["updates"] * d["lambda"])[on], ".", ms=4,
                color=COLOR[rule], label=rule)
    r = np.linspace(1, 20)
    ax.plot(r, 0.6 * (r - np.log(2)), "--", color="grey", label="lower bound")
    ax.legend()
    save(fig, "start_term")


def images():
    d = read("images.csv")
    fig, ax = panel("share of background pixels", "their share of the updates")
    for rule in ("uniform", "gain", "greenkhorn"):
        ax.plot(d["background_pixels"], d[f"{rule}_background_updates"], ".", ms=3,
                color=COLOR[rule], label=rule)
    ax.legend()
    save(fig, "image_background")


def running_time():
    d = read("running_time.csv")
    on = d["cores"] == 1
    methods = [m for m in dict.fromkeys(d["method"]) if m != "greenkhorn"]
    key = np.unique(np.column_stack([d[c] for c in ("n", "m", "epsilon", "alpha", "seed")]),
                    axis=0, return_inverse=True)[1].ravel()
    fig, ax = panel("time relative to Greenkhorn, one core", "", xscale="log")
    for y, m in enumerate(methods):
        x = [np.median(d["time_s"][on & (key == k) & (d["method"] == m)])
             / np.median(d["time_s"][on & (key == k) & (d["method"] == "greenkhorn")])
             for k in np.unique(key)]
        ax.plot(x, np.full(len(x), y) + np.linspace(-0.25, 0.25, len(x)), ".", ms=4)
        ax.plot([np.median(x)] * 2, [y - 0.35, y + 0.35], "k-")
    ax.set_yticks(range(len(methods)), methods)
    ax.axvline(1, ls="--", color="grey", lw=1)
    save(fig, "running_time")


if __name__ == "__main__":
    for part in (random_instances, lower_bound, single_instances, start_term, images,
                 running_time):
        try:
            part()
        except FileNotFoundError as err:
            print(f"{part.__name__}: {err.filename} is missing")
    print(f"figures in {OUT}")
