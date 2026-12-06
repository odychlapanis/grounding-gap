# Appendix J: alternative alignment metrics

`alternative_metrics.py` repeats the comparison of the two tasks with Spearman correlation and
representational similarity analysis (RSA), next to Pearson.

| Result | Content |
| :--- | :--- |
| `results/matched_metrics.md` | 93 shared words: Pearson and Spearman on the 3 shared categories, RSA on all dimensions of each task (14 rating dimensions, 4 generation categories) |
| `results/full_word_set_metrics.md` | Each task on its own word set (751 and 293 words), with 95% bootstrap intervals over words |
