# The Grounding Gap: How LLMs Anchor the Meaning of Abstract Concepts Differently from Humans

Code, data, and sample runs accompanying the paper.

[![Paper](https://img.shields.io/badge/Paper-arXiv:2605.08837-B31B1B.svg)](https://arxiv.org/abs/2605.08837)

## Leaderboard: Experiment 1

Pearson r between model and human category profiles over the 293 abstract words of Harpaintner et al. (2018), 10 runs per model. Mean r is the mean over the four categories.

| Rank | Model | Mean r | Sensorimotor | Internal | Social | Verbal |
| ---: | :--- | :---: | :---: | :---: | :---: | :---: |
| | *Estimated human ceiling* | *0.767* | *0.757* | *0.749* | *0.796* | *0.768* |
| 1 | Llama 3.1 70B | 0.375 | 0.344 | 0.464 | 0.424 | 0.267 |
| 2 | Qwen3 8B | 0.373 | 0.351 | 0.390 | 0.462 | 0.288 |
| 3 | Gemini 2.5 Flash-Lite | 0.348 | 0.276 | 0.382 | 0.456 | 0.278 |
| 4 | Qwen3 4B | 0.312 | 0.326 | 0.402 | 0.316 | 0.203 |
| 5 | GPT-OSS 20B | 0.302 | 0.326 | 0.255 | 0.429 | 0.196 |
| 6 | GPT-5.4 | 0.301 | 0.332 | 0.258 | 0.400 | 0.213 |
| 7 | Gemini 2.5 Flash | 0.296 | 0.291 | 0.310 | 0.364 | 0.218 |
| 8 | Qwen3-VL 4B | 0.295 | 0.344 | 0.251 | 0.326 | 0.260 |
| 9 | Gemma 3 12B | 0.292 | 0.277 | 0.283 | 0.357 | 0.251 |
| 10 | Qwen3-VL 30B | 0.292 | 0.278 | 0.240 | 0.412 | 0.237 |
| 11 | Llama 3.1 8B | 0.283 | 0.186 | 0.356 | 0.406 | 0.185 |
| 12 | Claude Sonnet 4.6 | 0.277 | 0.287 | 0.242 | 0.352 | 0.225 |
| 13 | Qwen3-VL 8B | 0.273 | 0.313 | 0.256 | 0.325 | 0.199 |
| 14 | Gemma 3 4B | 0.270 | 0.279 | 0.266 | 0.291 | 0.244 |
| 15 | Claude Opus 4.6 | 0.264 | 0.203 | 0.205 | 0.362 | 0.284 |
| 16 | Claude Haiku 4.5 | 0.258 | 0.250 | 0.196 | 0.310 | 0.277 |
| 17 | Gemini 3.1 Pro | 0.256 | 0.307 | 0.163 | 0.383 | 0.171 |
| 18 | Gemini 3.1 Flash-Lite | 0.223 | 0.264 | 0.134 | 0.279 | 0.216 |
| 19 | Gemini 3 Flash | 0.216 | 0.251 | 0.182 | 0.294 | 0.137 |
| 20 | GPT-OSS 120B | 0.199 | 0.210 | 0.238 | 0.230 | 0.116 |
| 21 | Gemma 3 27B | 0.196 | 0.262 | 0.115 | 0.262 | 0.144 |

The leaderboards of Experiment 2 and of the Rating Experiment are in [`property_generation_experiments/evaluations.md`](property_generation_experiments/evaluations.md) and [`rating_experiment/evaluations.md`](rating_experiment/evaluations.md).

## Getting started

The shipped `requirements.txt` and `.env.example` at the root of this repository cover every script under every experiment.

```setup
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
$EDITOR .env  # paste your OPENROUTER_API_KEY
```

Each experiment has its own folder with a README: [`property_generation_experiments/`](property_generation_experiments/) (Experiments 1 and 2), [`rating_experiment/`](rating_experiment/), [`mechanistic_analysis/`](mechanistic_analysis/) (SAE analysis) and [`robustness_experiments/`](robustness_experiments/) (Appendices I, J, N and O).

## Dataset for Experiment 2

The Kelly et al. (2024) data used in Experiment 2 is not bundled (see [`DATA_LICENSES.md`](DATA_LICENSES.md)). One additional step fetches it from the authors' OSF project:

```fetch
python property_generation_experiments/data/experiment_2/fetch_kelly.py
```

## Reproducibility

The exact model id and the setup used for each model are listed in [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md). Other setups can give slightly different scores. For seven models the score also depends on how answers in the wrong format are handled, as shown in [`parsing_comparison/`](parsing_comparison/).

## Corrections

**December 2026.** The human ceiling published for Experiment 1 (0.974) was overestimated: the estimate assumed about 240 human properties per word, while Harpaintner et al. (2018) collected about 34. The corrected ceiling is **0.767**, computed by [`property_generation_experiments/human_ceiling.py`](property_generation_experiments/human_ceiling.py).

A few other values in this repository have been recomputed more accurately and can differ slightly from the paper.

## Acknowledgments

We thank Cyrus Eosphoros for a careful replication of our experiments, which led to a more accurate estimate of the human ceiling in Experiment 1, among other corrections. We also thank Asya Ünal, whose replication showed how the handling of answers in the wrong format affects the scores of some models.

O. S. Chlapanis was supported by project MIS 5154714 of the National Recovery and Resilience Plan Greece 2.0, funded by the European Union under NextGenerationEU. O. Menis Mastromichalakis was supported by the project DECOLLAGE (ERC-2022-CoG 101088763) and through national funds and co-funded EU funds under UID/50008: Instituto de Telecomunicações. C. H. Papadimitriou was supported by NSF grants CCF-2212233 and CCF-2332922, by ONR MURI grant N00014-25-1-2116, by the NSF AI Institute for Artificial and Natural Intelligence, and by the ERC grant NEAGT (101267783).

## Citation

```bibtex
@inproceedings{chlapanis2026groundinggap,
      title={The Grounding Gap: How LLMs Anchor the Meaning of Abstract Concepts Differently from Humans},
      author={Odysseas S. Chlapanis and Orfeas Menis Mastromichalakis and Christos H. Papadimitriou},
      booktitle={Advances in Neural Information Processing Systems},
      year={2026},
      url={https://neurips.cc/virtual/2026/loc/paris/poster/155877},
}
```

## License

Source code in this repository is released under Apache License 2.0 (see [`LICENSE`](LICENSE)). Third-party datasets retain their original licenses (Harpaintner 2018 and Troche 2017 under CC-BY 4.0; Kelly 2024 fetched on demand from OSF and not redistributed). See [`DATA_LICENSES.md`](DATA_LICENSES.md) for the full per-dataset notice.
