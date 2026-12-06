"""Rating vs. property generation on the same words and categories (Appendix I,
"Matched words and categories").

  words       the 93 words present in both stimulus sets
  categories  Sensorimotor, Internal, Social

A word for which a model produced only Verbal properties is left out for that
model.

Usage:
    python matched_words.py
"""

import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import common as C  # noqa: E402

CATS = C.SHARED_CATEGORIES


def generation_shared(df: pd.DataFrame) -> pd.DataFrame:
    """Keep the three shared categories and rescale them to sum to 1 per word."""
    cols = [C.SHARED_GEN_COLS[c] for c in CATS]
    total = df[cols].sum(axis=1).replace(0, np.nan)
    out = df[cols].div(total, axis=0)
    out.columns = CATS
    out.insert(0, "word", df["word"].values)
    return out.dropna()


def rating_shared(df: pd.DataFrame) -> pd.DataFrame:
    """Per-word rating per category: mean over that category's dimensions."""
    out = pd.DataFrame({"word": df["word"].values})
    for cat in CATS:
        out[cat] = df[C.SHARED_RATING_DIMS[cat]].mean(axis=1).values
    return out


def shared_words() -> list:
    return sorted(set(C.generation_norms()["word"]) & set(C.rating_norms()["word"]))


def mean_r(human: pd.DataFrame, model: pd.DataFrame, words, corr=stats.pearsonr) -> float:
    m = human.merge(model, on="word", suffixes=("_h", "_m"))
    m = m[m["word"].isin(words)]
    return float(np.mean([corr(m[f"{c}_h"], m[f"{c}_m"])[0] for c in CATS]))


def rating_ceiling(words) -> float:
    rel = C.rating_reliability(words)
    return float(np.mean([np.nanmean([rel[d] for d in C.SHARED_RATING_DIMS[c]]) for c in CATS]))


def main():
    words = shared_words()
    human_gen = generation_shared(C.generation_norms())
    human_rat = rating_shared(C.rating_norms())

    rows = []
    for model, run_paths in C.generation_models().items():
        rows.append({
            "model": model,
            "rating_r": mean_r(human_rat, rating_shared(C.rating_profile(model)), words),
            "generation_r": mean_r(human_gen, generation_shared(C.generation_profile(run_paths)), words),
        })
    per_model = pd.DataFrame(rows)

    ceil_rat = rating_ceiling(words)
    ceil_gen = C.generation_ceiling(words, cats=[C.SHARED_GEN_COLS[c] for c in CATS])
    r_rat, r_gen = per_model["rating_r"].mean(), per_model["generation_r"].mean()
    pct_rat, pct_gen = 100 * r_rat / ceil_rat, 100 * r_gen / ceil_gen
    print(C.write_table(
        os.path.join(HERE, "results", "matched_words.md"),
        "Rating vs. property generation on shared words and categories",
        f"{len(words)} shared words, 3 shared categories, mean over {len(per_model)} models.",
        ["", "Mean r", "Ceiling", "r / ceiling"],
        [["Rating", f"{r_rat:.3f}", f"{ceil_rat:.3f}", f"{pct_rat:.1f}%"],
         ["Generation", f"{r_gen:.3f}", f"{ceil_gen:.3f}", f"{pct_gen:.1f}%"],
         ["Difference", f"{r_rat - r_gen:+.3f}", f"{ceil_rat - ceil_gen:+.3f}",
          f"{pct_rat - pct_gen:+.1f} pp"]]))


if __name__ == "__main__":
    main()
