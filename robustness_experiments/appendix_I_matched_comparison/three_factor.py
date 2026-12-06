"""Rating task in the three-factor space (Appendix I, "Three-factor reduction").

Human and model ratings are projected onto the three factors of Troche et al.
(2017) with the weights in data/troche_factor_loadings.csv. Model ratings are
standardized with the human mean and SD.

Usage:
    python three_factor.py
"""

import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import common as C  # noqa: E402

FACTORS = ["endogenous", "exogenous", "magnitude"]


def load_loadings() -> pd.DataFrame:
    return pd.read_csv(os.path.join(HERE, "data", "troche_factor_loadings.csv")).set_index("dimension")


def factor_scores(ratings: pd.DataFrame, loadings: pd.DataFrame) -> pd.DataFrame:
    df = ratings.dropna(subset=C.DIMS)
    z = (df[C.DIMS] - loadings.loc[C.DIMS, "human_mean"]) / loadings.loc[C.DIMS, "human_sd"]
    out = pd.DataFrame({"word": df["word"].values})
    for f in FACTORS:
        out[f] = z.values @ loadings.loc[C.DIMS, f].values
    return out


def mean_r(human: pd.DataFrame, model: pd.DataFrame, words) -> float:
    m = human.merge(model, on="word", suffixes=("_h", "_m"))
    m = m[m["word"].isin(words)]
    return float(np.mean([stats.pearsonr(m[f"{f}_h"], m[f"{f}_m"])[0] for f in FACTORS]))


def main():
    loadings = load_loadings()
    human_ratings = C.rating_norms()
    human = factor_scores(human_ratings, loadings)
    models = {m: factor_scores(C.rating_profile(m), loadings) for m in C.rating_models()}
    full = set(human["word"])
    with open(os.path.join(HERE, "data", "abstract_half_words.txt")) as f:
        abstract = {w.strip() for w in f if w.strip()}

    rows = []
    for label, words in ((f"Full ({len(full)} words)", full),
                         (f"Abstract half ({len(abstract)} words)", abstract)):
        rs = [mean_r(human, prof, words) for prof in models.values()]
        rows.append([label, f"{float(np.mean(rs)):.3f}"])

    print(C.write_table(
        os.path.join(HERE, "results", "three_factor.md"),
        "Rating task in the three-factor space",
        f"Mean over {len(models)} models of the mean Pearson r over the three factors.",
        ["Word set", "Mean r"], rows))


if __name__ == "__main__":
    main()
