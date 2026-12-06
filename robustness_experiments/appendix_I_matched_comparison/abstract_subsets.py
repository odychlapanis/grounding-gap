"""Rating task on abstract words only (Appendix I, "Abstract words only").

  full           all 751 words
  random half    20 random draws of 376 words
  abstract half  the 378 most abstract words (data/abstract_half_words.txt)

Usage:
    python abstract_subsets.py
"""

import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import common as C  # noqa: E402

N_DRAWS, DRAW_SIZE, SEED = 20, 376, 42


def mean_r(human: pd.DataFrame, model: pd.DataFrame, words) -> float:
    m = human.merge(model, on="word", suffixes=("_h", "_m"))
    m = m[m["word"].isin(words)]
    rs = []
    for dim in C.DIMS:
        pair = m[[f"{dim}_h", f"{dim}_m"]].dropna()
        rs.append(stats.pearsonr(pair[f"{dim}_h"], pair[f"{dim}_m"])[0])
    return float(np.mean(rs))


def ceiling(words) -> float:
    return float(np.nanmean(list(C.rating_reliability(words).values())))


def main():
    human = C.rating_norms()
    models = {m: C.rating_profile(m) for m in C.rating_models()}
    full = sorted(human["word"])
    with open(os.path.join(HERE, "data", "abstract_half_words.txt")) as f:
        abstract = [w.strip() for w in f if w.strip()]

    rng = np.random.default_rng(SEED)
    draws = [list(rng.choice(full, DRAW_SIZE, replace=False)) for _ in range(N_DRAWS)]

    def score(words):
        return float(np.mean([mean_r(human, prof, set(words)) for prof in models.values()]))

    r_full, c_full = score(full), ceiling(full)
    r_abs, c_abs = score(abstract), ceiling(abstract)
    r_rand = float(np.mean([score(d) for d in draws]))
    c_rand = float(np.mean([ceiling(d) for d in draws]))

    rows = [
        [f"Full ({len(full)} words)", f"{r_full:.3f}", f"{c_full:.3f}", f"{100 * r_full / c_full:.1f}%"],
        [f"Random half ({N_DRAWS} draws of {DRAW_SIZE})", f"{r_rand:.3f}", f"{c_rand:.3f}",
         f"{100 * r_rand / c_rand:.1f}%"],
        [f"Abstract half ({len(abstract)} words)", f"{r_abs:.3f}", f"{c_abs:.3f}",
         f"{100 * r_abs / c_abs:.1f}%"],
    ]
    print(C.write_table(
        os.path.join(HERE, "results", "abstract_subsets.md"),
        "Rating task on abstract words only",
        f"Mean over {len(models)} models of the mean Pearson r over 14 dimensions.",
        ["Word set", "Mean r", "Ceiling", "r / ceiling"], rows))


if __name__ == "__main__":
    main()
