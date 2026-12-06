"""Text-only vs. multimodal model pairs (Appendix O): Qwen3 vs. Qwen3-VL at 4B
and at 8B.

Usage:
    python multimodal_pairs.py
"""

import os
import sys

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import common as C  # noqa: E402

PAIRS = [("Qwen3-4B vs. Qwen3-VL-4B", "qwen3-4b-2507", "qwen3-vl-4b"),
         ("Qwen3-8B vs. Qwen3-VL-8B", "qwen3-8b", "qwen3-vl-8b")]


def generation_r(profile, norms):
    m = norms.merge(profile, on="word", suffixes=("_h", "_m"))
    rs = {c: stats.pearsonr(m[f"{c}_h"], m[f"{c}_m"])[0] for c in C.GEN_CATS}
    return float(np.mean(list(rs.values()))), float(rs["SM"])


def rating_r(profile, norms):
    m = norms.merge(profile, on="word", suffixes=("_h", "_m"))
    rs = []
    for dim in C.DIMS:
        pair = m[[f"{dim}_h", f"{dim}_m"]].dropna()
        rs.append(stats.pearsonr(pair[f"{dim}_h"], pair[f"{dim}_m"])[0])
    return float(np.mean(rs))


def main():
    gen_norms, rat_norms, runs = C.generation_norms(), C.rating_norms(), C.generation_models()
    rows = []
    for label, text, vl in PAIRS:
        t_mean, t_sm = generation_r(C.generation_profile(runs[text]), gen_norms)
        v_mean, v_sm = generation_r(C.generation_profile(runs[vl]), gen_norms)
        rows.append([label, f"{v_mean - t_mean:+.3f}", f"{v_sm - t_sm:+.3f}",
                     f"{rating_r(C.rating_profile(text), rat_norms):.3f}",
                     f"{rating_r(C.rating_profile(vl), rat_norms):.3f}"])
    print(C.write_table(
        os.path.join(HERE, "results", "multimodal_pairs.md"),
        "Text-only vs. multimodal pairs",
        "Differences are multimodal minus text-only, on Experiment 1.",
        ["Pair", "Difference in Mean r", "Difference in Sensorimotor r",
         "Rating Mean r, text-only", "Rating Mean r, multimodal"], rows))


if __name__ == "__main__":
    main()
