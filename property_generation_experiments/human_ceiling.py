"""Estimated human ceiling for Experiment 1 (Harpaintner et al. 2018).

The published norms give, for each word, the proportion of generated properties
that fall in each category, pooled over participants. Participant-level responses
are not available, so the reliability of these proportions is estimated:

  1. Within-word variance of one participant's proportion: p (1 - p) / K (binomial).
  2. ICC(1) from the between-word and within-word variances.
  3. Spearman-Brown projection to the full panel of N participants.

In Harpaintner et al. (2018) each word was answered by N = 10 participants, who
listed K = 3.37 properties on average.

Usage:
    python human_ceiling.py
"""

import os
import sys
from typing import Dict

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.experiments import get_config

N_PARTICIPANTS = 10    # participants per word
K_PROPERTIES = 3.37    # mean number of properties per participant per word


def full_panel_reliability(p, n: float = N_PARTICIPANTS, k: float = K_PROPERTIES) -> float:
    """Reliability of per-word proportions `p` averaged over n participants x k properties."""
    p = np.asarray(p, dtype=float)
    s2_between = np.var(p, ddof=1)
    s2_within = np.mean(p * (1 - p) / k)
    icc = (s2_between - s2_within / n) / (s2_between + (n - 1) * s2_within / n)
    return float(n * icc / (1 + (n - 1) * icc))


def exp1_human_ceiling() -> Dict[str, float]:
    """Per-category ceiling and their mean, keyed like the leaderboard rows."""
    cfg = get_config(1)
    norms = cfg.load_norms()
    out = {cat: full_panel_reliability(norms[cat]) for cat in cfg.cats}
    out["mean"] = float(np.mean(list(out.values())))
    return out


def main():
    cfg = get_config(1)
    ceiling = exp1_human_ceiling()
    print(f"Experiment 1 human ceiling (N = {N_PARTICIPANTS}, K = {K_PROPERTIES})")
    for cat, label in zip(cfg.cats, cfg.cat_labels):
        print(f"  {label:<14}{ceiling[cat]:.3f}")
    print(f"  {'Mean':<14}{ceiling['mean']:.3f}")


if __name__ == "__main__":
    main()
