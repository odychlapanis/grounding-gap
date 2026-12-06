# Appendix I: controlled comparison of rating and generation

Three controls for the comparison between the rating task and property generation.

| Script | What it does | Result |
| :--- | :--- | :--- |
| `abstract_subsets.py` | Rating task on all words, on random halves, and on the abstract half | `results/abstract_subsets.md` |
| `three_factor.py` | Rating task scored on the three factors of Troche et al. (2017) | `results/three_factor.md` |
| `matched_words.py` | Both tasks on the 93 shared words and the 3 shared categories | `results/matched_words.md` |

## Data

- `data/abstract_half_words.txt`: the 378 most abstract of the 751 rating words (lower half of
  the concreteness norms released with the Troche et al. dataset).
- `data/troche_factor_loadings.csv`: human mean and SD of each rating dimension and its weight
  on each of the three factors. With these, the published factor scores are reproduced exactly
  from the 14 ratings.
- `rating_experiment/data/human_ratings_sd_n.csv` (in the rating experiment's folder): per-word
  SD and number of raters, used for the rating ceilings.

## Human ceilings

- Rating: per dimension, ICC from the published mean, SD and number of raters, projected to
  the full panel with Spearman-Brown, on the word set of each row.
- Generation: the estimator of `property_generation_experiments/human_ceiling.py`, applied to the 93 shared words and the 3 shared categories.
