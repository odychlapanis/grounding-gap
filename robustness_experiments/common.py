"""Shared loaders for the robustness experiments (Appendices I, J, N and O)."""

import ast
import glob
import os
import sys

import numpy as np
import pandas as pd

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
GEN = os.path.join(REPO, "property_generation_experiments")
RATING = os.path.join(REPO, "rating_experiment")
sys.path.insert(0, GEN)

from evaluate import aggregate, discover_models   # noqa: E402
from human_ceiling import full_panel_reliability  # noqa: E402
from src.experiments import get_config            # noqa: E402

GEN_CATS = ["SM", "IS_E", "SC", "VA"]
LABEL_TO_CAT = {
    "sensorimotor feature": "SM",
    "internal state and emotion": "IS_E",
    "social constellation": "SC",
    "association": "VA",
    "other abstract concept": "VA",
}

DIMS = ["emotion", "polarity", "social", "moral", "motion_self", "thought", "color",
        "taste_smell", "tactile", "visual_form", "auditory", "space", "quantity", "time"]

# The three categories shared by the two tasks (Appendix I).
SHARED_CATEGORIES = ["Sensorimotor", "Internal", "Social"]
SHARED_GEN_COLS = {"Sensorimotor": "SM", "Internal": "IS_E", "Social": "SC"}
SHARED_RATING_DIMS = {
    "Sensorimotor": ["color", "visual_form", "tactile", "taste_smell", "auditory", "motion_self"],
    "Internal": ["emotion", "polarity", "moral", "thought"],
    "Social": ["social"],
}


def norm(s) -> str:
    return str(s).strip().lower()


def generation_norms() -> pd.DataFrame:
    """Human norms of Experiment 1: word + the four category proportions."""
    df = get_config(1).load_norms()
    df["word"] = df["word"].map(norm)
    return df[["word"] + GEN_CATS]


def generation_models() -> dict:
    """model name -> list of coded run files."""
    return discover_models(get_config(1).coded_dir)


def generation_profile(run_paths) -> pd.DataFrame:
    """Per-word category proportions of one model, averaged over its runs."""
    df = aggregate(run_paths, GEN_CATS)
    df["word"] = df["word"].map(norm)
    return df


def generation_counts(run_paths) -> dict:
    """word -> number of coded properties per category, summed over runs."""
    out = {}
    for path in run_paths:
        df = pd.read_csv(path, keep_default_na=False)
        for word, codes in zip(df["word"], df["codes"]):
            counts = out.setdefault(norm(word), np.zeros(len(GEN_CATS)))
            try:
                labels = ast.literal_eval(codes)
            except (ValueError, SyntaxError):
                continue
            for label in labels:
                cat = LABEL_TO_CAT.get(norm(label))
                if cat is not None:
                    counts[GEN_CATS.index(cat)] += 1
    return out


def generation_ceiling(words=None, cats=GEN_CATS) -> float:
    """Estimated human ceiling of Experiment 1 on a word set (see human_ceiling.py)."""
    norms = generation_norms()
    if words is not None:
        norms = norms[norms["word"].isin(set(words))]
    return float(np.mean([full_panel_reliability(norms[c]) for c in cats]))


def rating_norms() -> pd.DataFrame:
    """Human mean rating per word: word + the 14 dimensions."""
    df = pd.read_csv(os.path.join(RATING, "data", "human_ground_truth_ratings.csv"))
    df["word"] = df["word"].map(norm)
    return df[["word"] + DIMS]


def rating_models() -> list:
    root = os.path.join(RATING, "ratings")
    return sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))


def rating_profile(model: str) -> pd.DataFrame:
    """Mean rating per word over the model's seeds: word + the 14 dimensions."""
    cols = {}
    for dim in DIMS:
        files = sorted(glob.glob(os.path.join(RATING, "ratings", model, dim, "seed_*.csv")))
        runs = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        runs["word"] = runs["word"].map(norm)
        runs["rating"] = pd.to_numeric(runs["rating"], errors="coerce")
        cols[dim] = runs.groupby("word")["rating"].mean()
    return pd.DataFrame(cols).reset_index().rename(columns={"index": "word"})


def rating_reliability(words=None) -> dict:
    """Full-panel human reliability of each rating dimension on a word set.

    ICC from the published per-word mean, SD and number of raters, projected to
    the full panel with Spearman-Brown. A dimension with no between-word
    variance left on the word set is returned as NaN.
    """
    d = pd.read_csv(os.path.join(RATING, "data", "human_ratings_sd_n.csv"))
    d = d[d["n"] >= 2]
    if words is not None:
        d = d[d["word"].isin(set(words))]
    out = {}
    for dim in DIMS:
        s = d[d["dimension"] == dim]
        within = np.mean(s["sd"] ** 2)
        between = np.var(s["mean"], ddof=1) - np.mean(s["sd"] ** 2 / s["n"])
        if between <= 0:
            out[dim] = np.nan
            continue
        icc = between / (between + within)
        n = s["n"].mean()
        out[dim] = float(n * icc / (1 + (n - 1) * icc))
    return out


def write_table(path: str, title: str, note: str, header: list, rows: list) -> str:
    """Write a small markdown table and return its text."""
    lines = [f"# {title}", "", note, "", "| " + " | ".join(header) + " |",
             "| " + " | ".join(["---"] * len(header)) + " |"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    text = "\n".join(lines) + "\n"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)
    return text
