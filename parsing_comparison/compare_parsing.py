"""Experiment 1 scores under three ways of handling answers in the wrong format.

Usage:
    python compare_parsing.py
"""

import os
import re
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
GEN = os.path.join(HERE, "..", "property_generation_experiments")
sys.path.insert(0, GEN)

from evaluate import correlate, discover_models, load_run  # noqa: E402
from src.experiments import get_config                     # noqa: E402
from src.parsers import parse_exp1_response                # noqa: E402

CFG = get_config(1)
CATS = CFG.cats
MIN_DIFF = 0.005  # models whose scores move by less than this are not listed


def unparsed_words(model: str, run: str) -> set:
    """Words whose saved raw answer the released parser cannot parse."""
    path = os.path.join(GEN, "generations", "exp1", f"{model}_run_{run}.csv")
    gen = pd.read_csv(path, keep_default_na=False)
    bad = gen[(gen["response"].str.strip() != "")
              & (gen["response"].map(lambda t: len(parse_exp1_response(t)) == 0))]
    return set(bad["word"].astype(str).str.strip())


def profiles(model: str, run_paths: list) -> dict:
    """Per-word category proportions of one model under the three variants."""
    paper, strict, left_out = [], [], []
    for path in run_paths:
        run = re.search(r"_run_(\d+)\.csv$", path).group(1)
        df = load_run(path, CATS)
        failed = df[CATS].sum(axis=1) == 0
        paper.append(df)
        left_out.append(df[~failed])
        s = df.copy()
        s.loc[s["word"].isin(unparsed_words(model, run)), CATS] = 0.0
        strict.append(s)
    mean = lambda frames: pd.concat(frames).groupby("word", as_index=False)[CATS].mean()
    n_failed = int(sum((f[CATS].sum(axis=1) == 0).sum() for f in paper))
    n_strict = int(sum((f[CATS].sum(axis=1) == 0).sum() for f in strict))
    return {"paper": mean(paper), "strict": mean(strict), "left_out": mean(left_out),
            "n_failed": n_failed, "n_failed_strict": n_strict,
            "n_answers": int(sum(len(f) for f in paper))}


def main():
    human = CFG.load_norms()
    rows = []
    for model, run_paths in discover_models(CFG.coded_dir).items():
        p = profiles(model, run_paths)
        r = {k: correlate(p[k], human, "word", CATS)["mean"] for k in ("paper", "strict", "left_out")}
        rows.append({"model": model, **r, "failed": p["n_failed"],
                     "failed_strict": p["n_failed_strict"], "answers": p["n_answers"]})
    df = pd.DataFrame(rows).sort_values("paper", ascending=False)
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    df.to_csv(os.path.join(HERE, "results", "parsing_comparison.csv"), index=False, float_format="%.4f")

    lines = ["# Experiment 1: Mean r under different parsing", "",
             "| Model | Parsing | Mean r | Failed answers | In the paper |",
             "| :--- | :--- | :---: | :---: | :---: |"]
    rest = []
    for _, x in df.iterrows():
        d_strict = abs(x.strict - x.paper) >= MIN_DIFF
        d_left = abs(x.left_out - x.paper) >= MIN_DIFF
        if not (d_strict or d_left):
            rest.append(x.model)
            continue
        lines.append(f"| `{x.model}` | as in the paper | {x.paper:.3f} | {x.failed} of {x.answers} | yes |")
        if d_strict:
            lines.append(f"| `{x.model}` | strict | {x.strict:.3f} | {x.failed_strict} of {x.answers} | |")
        if d_left:
            lines.append(f"| `{x.model}` | failed answers left out | {x.left_out:.3f} | | |")
    if rest:
        lines += ["", f"Not listed (all scores within {MIN_DIFF} of the paper's): "
                  + ", ".join(f"`{m}`" for m in rest) + "."]
    text = "\n".join(lines) + "\n"
    with open(os.path.join(HERE, "results", "parsing_comparison.md"), "w") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
