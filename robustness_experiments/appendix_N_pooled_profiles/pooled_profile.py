"""Pooled-model profiles for Experiment 1 (Appendix N).

Each word's profile is pooled across all 21 models: 40 coded properties per
word, drawn without replacement and spread evenly over the models (one or two
from each). The draw is repeated 1000 times.

Usage:
    python pooled_profile.py
"""

import os
import sys

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import common as C  # noqa: E402

POOL_SIZE, N_DRAWS, SEED = 40, 1000, 42


def mean_r(profile: np.ndarray, human: np.ndarray) -> float:
    return float(np.mean([stats.pearsonr(profile[:, k], human[:, k])[0] for k in range(human.shape[1])]))


def proportions(counts: np.ndarray) -> np.ndarray:
    total = counts.sum(axis=1, keepdims=True)
    return counts / np.where(total == 0, 1, total)


def draw(rng, counts: np.ndarray, m: int) -> np.ndarray:
    """Draw m properties per word without replacement from a model's coded properties."""
    out = np.zeros_like(counts)
    for i, row in enumerate(counts.astype(int)):
        take = min(m, int(row.sum()))
        if take > 0:
            out[i] = rng.multivariate_hypergeometric(row, take)
    return out


def main():
    norms = C.generation_norms()
    counts = {m: C.generation_counts(paths) for m, paths in C.generation_models().items()}
    words = sorted(set(norms["word"]).intersection(*[set(c) for c in counts.values()]))
    human = norms.set_index("word").loc[words, C.GEN_CATS].to_numpy(dtype=float)
    stacked = {m: np.stack([c[w] for w in words]) for m, c in counts.items()}

    names = list(stacked)
    base, rest = divmod(POOL_SIZE, len(names))
    rng = np.random.default_rng(SEED)
    vals = []
    for _ in range(N_DRAWS):
        extra = set(rng.choice(len(names), rest, replace=False))
        pooled = np.zeros_like(human)
        for j, m in enumerate(names):
            pooled += draw(rng, stacked[m], base + (1 if j in extra else 0))
        vals.append(mean_r(proportions(pooled), human))
    pooled_r = float(np.mean(vals))

    ceiling = C.generation_ceiling()
    print(C.write_table(
        os.path.join(HERE, "results", "pooled_profile.md"),
        "Pooled-model profiles, Experiment 1",
        f"{len(words)} words, {len(names)} models, {N_DRAWS} draws.",
        ["", "Mean r", "% of ceiling"],
        [["Estimated human ceiling", f"{ceiling:.3f}", "100.0%"],
         [f"Pooled over {len(names)} models, {POOL_SIZE} properties per word",
          f"{pooled_r:.3f}", f"{100 * pooled_r / ceiling:.1f}%"]]))


if __name__ == "__main__":
    main()
