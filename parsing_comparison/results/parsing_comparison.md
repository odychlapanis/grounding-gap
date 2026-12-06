# Experiment 1: Mean r under different parsing

| Model | Parsing | Mean r | Failed answers | In the paper |
| :--- | :--- | :---: | :---: | :---: |
| `qwen3-8b` | as in the paper | 0.373 | 33 of 2930 | yes |
| `qwen3-8b` | failed answers left out | 0.380 | | |
| `gemini-2.5-flash-lite` | as in the paper | 0.348 | 731 of 2930 | yes |
| `gemini-2.5-flash-lite` | failed answers left out | 0.398 | | |
| `gemini-2.5-flash` | as in the paper | 0.296 | 92 of 2930 | yes |
| `gemini-2.5-flash` | failed answers left out | 0.301 | | |
| `gemma-3-12b-it` | as in the paper | 0.292 | 2 of 2930 | yes |
| `gemma-3-12b-it` | strict | 0.160 | 1367 of 2930 | |
| `llama-3.1-8b` | as in the paper | 0.283 | 1163 of 2930 | yes |
| `llama-3.1-8b` | strict | 0.291 | 1201 of 2930 | |
| `llama-3.1-8b` | failed answers left out | 0.341 | | |
| `gpt-oss-120b` | as in the paper | 0.199 | 491 of 2930 | yes |
| `gpt-oss-120b` | failed answers left out | 0.238 | | |
| `gemma-3-27b-it` | as in the paper | 0.196 | 2 of 2930 | yes |
| `gemma-3-27b-it` | strict | 0.140 | 810 of 2930 | |

Not listed (all scores within 0.005 of the paper's): `llama-3.1-70b`, `qwen3-4b-2507`, `gpt-oss-20b`, `openai-gpt-5.4`, `qwen3-vl-4b`, `qwen3-vl-30b`, `claude-sonnet-4.6`, `qwen3-vl-8b`, `gemma-3-4b-it`, `claude-opus-4.6`, `claude-haiku-4.5`, `gemini-3.1-pro`, `gemini-3.1-flash-lite`, `gemini-3-flash`.
