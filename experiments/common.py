"""Shared helpers of the experiments: parallel runs and CSV files."""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")  # the parallelism is over the instances

RESULTS = Path(__file__).resolve().parents[1] / "results"


def arguments(description: str) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=description.strip().splitlines()[0])
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--out", type=Path, default=RESULTS, help="directory of the CSV files")
    ap.add_argument("--quick", action="store_true",
                    help="a small part of the runs, for a first look")
    return ap


def parallel(fn, specs, jobs: int):
    from joblib import Parallel, delayed
    return Parallel(n_jobs=jobs, batch_size=1, verbose=2)(delayed(fn)(*s) for s in specs)


def write(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows({k: f"{v:.12g}" if isinstance(v, float) else v for k, v in r.items()}
                    for r in rows)
    print(f"wrote {len(rows)} rows to {path}")


def read(name: str, folder: Path = RESULTS) -> dict:
    """A CSV file as a dictionary of NumPy arrays."""
    import numpy as np
    with open(folder / name, newline="") as f:
        rows = list(csv.DictReader(f))

    def column(k):
        try:
            return np.array([float(r[k]) for r in rows])
        except ValueError:
            return np.array([r[k] for r in rows])
    return {k: column(k) for k in rows[0]}
