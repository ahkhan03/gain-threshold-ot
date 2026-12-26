"""Running time of six methods in one compiled C program (running_time.c).

39 instances from the population of random_instances.py; seven repetitions on one core
and, on nine of the instances, on 2 to 16 cores. The order of all runs is random and the
repetitions are the outermost loop, so a slow drift of the machine enters all methods.
Needs gcc and an idle machine: the program stops when the load is above 1.5. The full
run takes about ten minutes. The stored results/running_time.csv was measured on an AMD
Ryzen 9 7940HX with gcc 15.2; other processes used about one core during the runs.
"""

import json
import os
import random
import subprocess
import tempfile
from pathlib import Path

from common import arguments, write

import numpy as np

from gain_threshold_ot import random_problem

METHODS = ("greenkhorn", "sinkhorn", "uniform_one", "uniform_side", "gain_one", "gain_side")
SOURCE = Path(__file__).with_suffix(".c")
PINNED = {"OMP_PLACES": "cores", "OMP_PROC_BIND": "close", "OMP_DYNAMIC": "false"}
COLUMNS = ("n", "m", "epsilon", "alpha", "seed", "method", "cores", "repetition", "time_s",
           "updates", "sides", "sweeps", "marginal_error", "setup_s", "select_s", "update_s",
           "test_s", "load")


def instances(quick: bool):
    """(n, m, epsilon, alpha, seed, used for the runs on several cores)"""
    seeds = (3000,) if quick else (3000, 3001, 3002)
    sizes = (128,) if quick else (128, 256)
    out = [(n, n, eps, alpha, s, eps == 0.16 and s == 3000)
           for n in sizes for eps in (0.08, 0.16) for alpha in (10.0, 1.5, 0.1) for s in seeds]
    return out if quick else out + [(128, 512, 0.08, 1.5, s, True) for s in seeds]


def build(folder: Path) -> Path:
    program = folder / "running_time"
    subprocess.run(["gcc", "-O3", "-march=native", "-fopenmp", "-o", str(program),
                    str(SOURCE), "-lm"], check=True)
    return program


def write_instance(path: Path, n, m, epsilon, alpha, seed) -> None:
    pr = random_problem(n, m, epsilon, alpha, seed)
    head = [n, m, epsilon, alpha, seed, 97 * seed + 11]
    np.concatenate([head, pr.a, pr.b, pr.cost.ravel()]).astype("<f8").tofile(path)


def run_tasks(program: Path, tasks: list[str], folder: Path) -> list[dict]:
    task_file, out_file = folder / "tasks", folder / "out"
    task_file.write_text("\n".join(tasks) + "\n")
    subprocess.run([str(program), str(task_file), str(out_file)], check=True,
                   env={**os.environ, **PINNED})
    return [json.loads(line) for line in out_file.read_text().splitlines()]


def main() -> None:
    ap = arguments(__doc__)
    ap.add_argument("--repetitions", type=int, default=7)
    ap.add_argument("--max-load", type=float, default=1.5)
    args = ap.parse_args()
    os.environ.pop("OMP_NUM_THREADS", None)
    if os.getloadavg()[0] > args.max_load:
        raise SystemExit(f"the load is {os.getloadavg()[0]:.1f}; times would be unreliable")
    repetitions = 1 if args.quick else args.repetitions
    cores = [c for c in (2, 4, 8, 16) if c <= (os.cpu_count() or 1)]
    rng = random.Random(17)
    rows = []
    with tempfile.TemporaryDirectory() as name:
        folder = Path(name)
        program = build(folder)
        problems = instances(args.quick)
        for i, (*spec, _) in enumerate(problems):
            write_instance(folder / f"{i}.bin", *spec)
        for several in (False, True):
            for rep in range(repetitions):
                order = [i for i, p in enumerate(problems) if p[-1] or not several]
                rng.shuffle(order)
                for i in order:
                    tasks = [f"{method} {c} 1 {folder / f'{i}.bin'}" for method in METHODS
                             for c in (cores if several else (1,))]
                    rng.shuffle(tasks)
                    for row in run_tasks(program, tasks, folder):
                        row.update(epsilon=row["eps"], repetition=rep)
                        rows.append({k: row[k] for k in COLUMNS})
                print(f"{'several cores' if several else 'one core'}: repetition {rep + 1}")
    write(rows, args.out / "running_time.csv")


if __name__ == "__main__":
    main()
