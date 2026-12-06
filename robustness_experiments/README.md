# Robustness experiments

Code and results for the controls in Appendices I, J, N and O of the paper.

| Folder | Topic | Paper |
| :--- | :--- | :--- |
| `appendix_I_matched_comparison` | Rating vs. generation: abstract words, three factors, shared words | App. I |
| `appendix_J_alternative_metrics` | Spearman correlation and RSA | App. J |
| `appendix_N_pooled_profiles` | Profiles pooled over all models | App. N |
| `appendix_O_multimodal_pairs` | Text-only vs. multimodal pairs | App. O |

Each folder has its scripts, a `results/` folder with the tables they write, and a README.

Appendices K, L and M used additional model generations that are not part of this repository.

The scripts read only the human norms and model runs shipped under
`property_generation_experiments/` and `rating_experiment/`, through `common.py`. Use the
environment described in the top-level README and run them from their own folder, for example:

```
cd appendix_I_matched_comparison
python matched_words.py
```
