# Parsing comparison (Experiment 1)

How much the Experiment 1 scores depend on the handling of answers that do not follow the requested format (`properties: a, b, c, d`).

`compare_parsing.py` scores every model in three ways, from the released files:

| Parsing | What it does |
| :--- | :--- |
| as in the paper | The scores of the leaderboard. An answer without parsed properties counts as zero for that run. For Gemma 3 12B and 27B, answers that list the properties without the `properties:` label were accepted. |
| strict | The released parser is applied again to the saved raw answer. Every answer it cannot parse counts as zero. |
| failed answers left out | Answers without parsed properties are left out of the average instead of counting as zero. |

The result is in [`results/parsing_comparison.md`](results/parsing_comparison.md), with all models in `results/parsing_comparison.csv`. The table lists the models whose Mean r moves by 0.005 or more.

```
python compare_parsing.py
```
