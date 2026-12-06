# Reproducibility

The exact model id, the setup and the model build used for the property-generation runs of each model in the leaderboard.

| Model | Model id | Setup | Build and precision | Thinking |
| :--- | :--- | :--- | :--- | :---: |
| Claude Opus 4.6 | `anthropic/claude-opus-4-6` | OpenRouter | N/A | no |
| Claude Sonnet 4.6 | `anthropic/claude-sonnet-4-6` | OpenRouter | N/A | no |
| Claude Haiku 4.5 | `anthropic/claude-haiku-4.5` | OpenRouter | N/A | no |
| GPT-5.4 | `openai/gpt-5.4` | OpenRouter | N/A | no |
| Gemini 3.1 Pro | `gemini-3.1-pro-preview` | Gemini API | N/A | yes |
| Gemini 3.1 Flash-Lite | `gemini-3.1-flash-lite-preview` | Gemini API | N/A | yes |
| Gemini 3 Flash | `gemini-3-flash-preview` | Gemini API | N/A | yes |
| Gemini 2.5 Flash | `gemini-2.5-flash` | Gemini API | N/A | yes |
| Gemini 2.5 Flash-Lite | `gemini-2.5-flash-lite` | Gemini API | N/A | no |
| GPT-OSS 120B | `openai/gpt-oss-120b` | LM Studio, Mac Studio (M3 Ultra, 512 GB RAM) | [`lmstudio-community/gpt-oss-120b-GGUF`](https://huggingface.co/lmstudio-community/gpt-oss-120b-GGUF), GGUF, MXFP4 | yes |
| GPT-OSS 20B | `openai/gpt-oss-20b` | OpenRouter | N/A | yes |
| Llama 3.1 70B | `meta-llama-3.1-70b-instruct` | LM Studio, Mac Studio (M3 Ultra, 512 GB RAM) | [`lmstudio-community/Meta-Llama-3.1-70B-Instruct-GGUF`](https://huggingface.co/lmstudio-community/Meta-Llama-3.1-70B-Instruct-GGUF), GGUF, Q8_0 | no |
| Llama 3.1 8B | `meta-llama-3.1-8b-instruct@bf16` | LM Studio, Mac Studio (M3 Ultra, 512 GB RAM) | [`mlx-community/Meta-Llama-3.1-8B-Instruct-bf16`](https://huggingface.co/mlx-community/Meta-Llama-3.1-8B-Instruct-bf16), MLX, bf16 | no |
| Qwen3 8B | `qwen/qwen3-8b` | LM Studio, Mac Studio (M3 Ultra, 512 GB RAM) | [`lmstudio-community/Qwen3-8B-GGUF`](https://huggingface.co/lmstudio-community/Qwen3-8B-GGUF), GGUF, Q8_0 | yes |
| Qwen3 4B | `qwen/qwen3-4b-2507` | LM Studio, Mac Studio (M3 Ultra, 512 GB RAM) | [`lmstudio-community/Qwen3-4B-Instruct-2507-GGUF`](https://huggingface.co/lmstudio-community/Qwen3-4B-Instruct-2507-GGUF), GGUF, Q8_0 | no |
| Qwen3-VL 30B | `qwen/qwen3-vl-30b` | LM Studio, Mac Studio (M3 Ultra, 512 GB RAM) | [`lmstudio-community/Qwen3-VL-30B-A3B-Instruct-GGUF`](https://huggingface.co/lmstudio-community/Qwen3-VL-30B-A3B-Instruct-GGUF), GGUF, Q8_0 | no |
| Qwen3-VL 8B | `qwen/qwen3-vl-8b` | LM Studio, Mac Studio (M3 Ultra, 512 GB RAM) | [`lmstudio-community/Qwen3-VL-8B-Instruct-GGUF`](https://huggingface.co/lmstudio-community/Qwen3-VL-8B-Instruct-GGUF), GGUF, Q8_0 | no |
| Qwen3-VL 4B | `qwen/qwen3-vl-4b` | LM Studio, Mac Studio (M3 Ultra, 512 GB RAM) | [`lmstudio-community/Qwen3-VL-4B-Instruct-GGUF`](https://huggingface.co/lmstudio-community/Qwen3-VL-4B-Instruct-GGUF), GGUF, Q8_0 | no |
| Gemma 3 27B | `google/gemma-3-27b-it` | Hugging Face Transformers, Quadro RTX 6000 GPUs | bf16 | no |
| Gemma 3 12B | `google/gemma-3-12b-it` | Hugging Face Transformers, Quadro RTX 6000 GPUs | bf16 | no |
| Gemma 3 4B | `google/gemma-3-4b-it` | Hugging Face Transformers, Quadro RTX 6000 GPUs | bf16 | no |

**Temperature.** All runs used temperature 1.0, except the Gemma 3 models, which used 0.6. The Gemma 3 models are the ones used in the SAE experiments, where higher temperatures gave unstable outputs.

**Thinking.** The human task asks for spontaneous answers, so it is preferable that models answer without thinking. The last column shows whether each model used thinking.

**Parsing.** The folder [`parsing_comparison/`](parsing_comparison/) shows how the scores change under different handling of answers in the wrong format.
