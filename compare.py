"""
Compare Snake v1 (11 features) vs v2 (14 features, flood-fill) across seeds.

Usage:
    python compare.py                       # seeds 0 1 2, 300 games each
    python compare.py --games 150 --seeds 0 1 2 3 4

Runs in parallel, does not overwrite model/ or training_plot.png.
Saves each learning curve as plot_<version>_seed<seed>.png and both versions in comparison.png.
Reports final mean(50) = mean score of the last 50 training games.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np


def run(job):
    version, seed, n_games = job
    import torch
    torch.set_num_threads(1)               # one core per worker, runs stay independent
    from train import plot, train
    scores = train(n_games, seed=seed, v2=(version == "v2"), save=False, verbose=False)
    means = [float(np.mean(scores[max(0, i - 49):i + 1])) for i in range(len(scores))]
    plot(scores, means, path=f"plot_{version}_seed{seed}.png")
    return version, seed, float(np.mean(scores[-50:])), max(scores), means


def plot_comparison(results, path="comparison.png"):
    """Mean(50) curve per version: line = average over seeds, band = min..max across seeds."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.figure(figsize=(9, 5))
    for version, colour in (("v1", "#4c78a8"), ("v2", "#e45756")):
        curves = np.array([m for v, _, _, _, m in results if v == version])
        x = np.arange(1, curves.shape[1] + 1)
        label = "v1: 11 features" if version == "v1" else "v2: + flood-fill space"
        plt.plot(x, curves.mean(axis=0), color=colour, linewidth=2, label=label)
        plt.fill_between(x, curves.min(axis=0), curves.max(axis=0), color=colour, alpha=0.2)
    plt.xlabel("Game")
    plt.ylabel("Mean score (last 50 games)")
    plt.title(f"v1 vs v2 across {curves.shape[0]} seeds (band = min..max)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", type=int, default=300)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args()

    jobs = [(v, s, args.games) for v in ("v1", "v2") for s in args.seeds]
    with ProcessPoolExecutor() as pool:
        results = list(pool.map(run, jobs))

    print(f"\n{'version':8}{'seed':>5}{'final mean(50)':>16}{'best':>6}")
    for v, s, m, b, _ in results:
        print(f"{v:8}{s:>5}{m:>16.2f}{b:>6}")
    print()
    for v in ("v1", "v2"):
        ms = np.array([m for vv, _, m, _, _ in results if vv == v])
        print(f"{v}: final mean(50) = {ms.mean():.2f} ± {ms.std(ddof=1):.2f}  (n={len(ms)}, sample std)")
    plot_comparison(results)
    print("Saved comparison.png")
