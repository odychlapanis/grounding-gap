"""Spearman correlation and representational similarity analysis (Appendix J).

RSA: for each task, a word-by-word dissimilarity matrix (1 - Pearson r between
word vectors) is built from the human vectors and from the model's vectors, on
the 14 rating dimensions or the 4 generation categories. The score is the
Spearman correlation between the two matrices' upper triangles.

Bootstrap: words are resampled with replacement and every model is rescored.
The interval is the 2.5 to 97.5 percentile range of the mean over models.
Pearson and Spearman use 1000 draws, RSA 200. Spearman is Pearson on ranks
taken once on the full word set.

Usage:
    python alternative_metrics.py
"""

import os
import sys

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import pdist

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "appendix_I_matched_comparison"))
import common as C            # noqa: E402
import matched_words as MW    # noqa: E402

N_BOOT, N_BOOT_RSA, SEED = 1000, 200, 42
FRONTIER = {"claude-opus-4.6": "Claude Opus 4.6", "openai-gpt-5.4": "GPT-5.4",
            "gemini-3.1-pro": "Gemini 3.1 Pro"}


def rsa(human: np.ndarray, model: np.ndarray) -> float:
    with np.errstate(invalid="ignore", divide="ignore"):
        h, m = pdist(human, metric="correlation"), pdist(model, metric="correlation")
    ok = np.isfinite(h) & np.isfinite(m)
    return float(stats.spearmanr(h[ok], m[ok])[0])


def matrix(df: pd.DataFrame, words, cols) -> np.ndarray:
    return df.set_index("word").reindex(words)[cols].to_numpy(dtype=float)


def column_r(h: np.ndarray, m: np.ndarray) -> float:
    """Mean over columns of the Pearson r between two matrices."""
    hc, mc = h - h.mean(0), m - m.mean(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (hc * mc).sum(0) / np.sqrt((hc ** 2).sum(0) * (mc ** 2).sum(0))
    return float(np.mean(r[np.isfinite(r)]))


def matched_table(gen_models, gen_norms, rat_norms):
    words = MW.shared_words()
    human_gen, human_rat = MW.generation_shared(gen_norms), MW.rating_shared(rat_norms)
    h_rat14, h_gen4 = matrix(rat_norms, words, C.DIMS), matrix(gen_norms, words, C.GEN_CATS)
    rows = []
    for model, run_paths in gen_models.items():
        rat, gen = C.rating_profile(model), C.generation_profile(run_paths)
        rec = {"model": model}
        for name, corr in (("pearson", stats.pearsonr), ("spearman", stats.spearmanr)):
            rec[f"{name}_rating"] = MW.mean_r(human_rat, MW.rating_shared(rat), words, corr)
            rec[f"{name}_generation"] = MW.mean_r(human_gen, MW.generation_shared(gen), words, corr)
        rec["rsa_rating"] = rsa(h_rat14, matrix(rat, words, C.DIMS))
        rec["rsa_generation"] = rsa(h_gen4, matrix(gen, words, C.GEN_CATS))
        rows.append(rec)
    df = pd.DataFrame(rows)

    out = []
    for name, label in (("pearson", "Pearson"), ("spearman", "Spearman"), ("rsa", "RSA")):
        t, g = df[f"{name}_rating"].mean(), df[f"{name}_generation"].mean()
        out.append([label, f"{t:.3f}", f"{g:.3f}", f"{t - g:+.3f}"])
    for model, label in FRONTIER.items():
        r = df[df["model"] == model].iloc[0]
        out.append([f"RSA, {label}", f"{r['rsa_rating']:.3f}", f"{r['rsa_generation']:.3f}",
                    f"{r['rsa_rating'] - r['rsa_generation']:+.3f}"])
    return C.write_table(
        os.path.join(HERE, "results", "matched_metrics.md"),
        "Alternative metrics, matched setup",
        f"{len(words)} shared words, mean over {len(df)} models. Pearson and Spearman use the "
        "3 shared categories. RSA uses all dimensions of each task (14 rating dimensions, "
        "4 generation categories).",
        ["Metric", "Rating", "Generation", "Gap"], out)


def full_table(gen_models, gen_norms, rat_norms):
    rng = np.random.default_rng(SEED)
    tasks = {
        "Rating": (sorted(rat_norms["word"]), C.DIMS, rat_norms,
                   [C.rating_profile(m) for m in C.rating_models()]),
        "Generation": (sorted(gen_norms["word"]), C.GEN_CATS, gen_norms,
                       [C.generation_profile(p) for p in gen_models.values()]),
    }
    rows = []
    for task, (words, cols, human, profiles) in tasks.items():
        h = matrix(human, words, cols)
        pairs = [(h, matrix(p, words, cols)) for p in profiles]
        keep = np.all([np.isfinite(m).all(1) for _, m in pairs], axis=0) & np.isfinite(h).all(1)
        pairs = [(hh[keep], mm[keep]) for hh, mm in pairs]
        ranked = [(stats.rankdata(hh, axis=0), stats.rankdata(mm, axis=0)) for hh, mm in pairs]
        n = int(keep.sum())

        def interval(fn, draws):
            vals = [fn(rng.integers(0, n, n)) for _ in range(draws)]
            return np.percentile(vals, [2.5, 97.5])

        for label, src in (("Pearson", pairs), ("Spearman", ranked)):
            fn = lambda idx, src=src: float(np.mean([column_r(hh[idx], mm[idx]) for hh, mm in src]))
            lo, hi = interval(fn, N_BOOT)
            rows.append([task, label, n, f"{fn(np.arange(n)):.3f}", f"[{lo:.3f}, {hi:.3f}]"])
        fn = lambda idx: float(np.mean([rsa(hh[idx], mm[idx]) for hh, mm in pairs]))
        lo, hi = interval(fn, N_BOOT_RSA)
        rows.append([task, "RSA", n, f"{fn(np.arange(n)):.3f}", f"[{lo:.3f}, {hi:.3f}]"])
    return C.write_table(
        os.path.join(HERE, "results", "full_word_set_metrics.md"),
        "Alternative metrics, each task on its own word set",
        "Mean over 21 models, with 95% bootstrap confidence intervals over words.",
        ["Task", "Metric", "Words", "Mean", "95% CI"], rows)


def main():
    gen_models, gen_norms, rat_norms = C.generation_models(), C.generation_norms(), C.rating_norms()
    print(matched_table(gen_models, gen_norms, rat_norms))
    print(full_table(gen_models, gen_norms, rat_norms))


if __name__ == "__main__":
    main()
