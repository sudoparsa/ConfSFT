<div align="center">

# Learning to Stop without Learning to Stop

### Self-Supervised Confidence Training Improves Reasoning Efficiency

**ICLR 2027**

Parsa Hosseini<sup>1,2</sup>, Akasha Tigalappanavara<sup>2</sup>, Sumit Nawathe<sup>1</sup>, Chenrui Fan<sup>1</sup>, Sourya Basu<sup>2</sup>,<br>
Genta Indra Winata<sup>2</sup>, Anirban Das<sup>2</sup>, Soheil Feizi<sup>1</sup>, Nima Chitsazan<sup>2</sup>

<sup>1</sup>University of Maryland &nbsp;&nbsp; <sup>2</sup>AI Foundations, Capital One

[![arXiv](https://img.shields.io/badge/arXiv-2609.31619-b31b1b.svg)](https://arxiv.org/abs/2609.31619)
[![Models](https://img.shields.io/badge/%F0%9F%A4%97%20Models-ConfSFT-yellow)](https://huggingface.co/collections/sudoparsa/confsft-6acfb5535250e9c07ae0727d)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

</div>

---

**ConfSFT** fine-tunes a reasoning model to predict its *own confidence* at intermediate points of its reasoning. The targets come from the model's own token probabilities, so no labels or gold answers are needed. The loss has **no term for length, stopping, or efficiency**, and inference is completely unchanged. Even so, the fine-tuned models reason more efficiently. Trained on only ~600 AIME problems, ConfSFT cuts generated tokens by **10–19% on average (up to 25% on individual benchmarks)** while largely maintaining accuracy. These results hold across Gemma, Qwen, Nemotron and GPT-OSS on math, science and coding benchmarks.

<p align="center">
  <img src="assets/method.png" width="92%" alt="ConfSFT overview">
</p>

## Contents

- [How it works](#how-it-works)
- [Results](#results)
- [Released models](#released-models)
- [Installation](#installation)
- [Data](#data)
- [Training](#training)
- [Inference](#inference)
- [Code structure](#code-structure)
- [Citation](#citation)

## How it works

Each **round** of ConfSFT is one pass of an on-policy loop:

1. **Generate rollouts.** The current policy samples reasoning trajectories for a fresh group of training problems, using the standard prompt (`{problem}` + *"Please reason step by step, and put your final answer within \boxed{}."*).
2. **Construct confidence labels.** At each *decision point* (by default every `Wait` inside the thinking block, up to 32 per trajectory), we append the answer-elicitation prompt `**Final Answer** The final answer is \boxed{` and greedily decode a trial answer. Its confidence $c_t$ is the geometric mean of the answer-token probabilities, which we round up onto a 50-level grid (`2%, 4%, …, 100%`).
3. **Confidence-supervised fine-tuning.** Each training example is
   `prompt ⊕ reasoning prefix ⊕ "From 0% (very low) to 100% (very high), my confidence in the answer so far is" ⊕ "72%"`.
   Cross-entropy is applied **only** to the label tokens (`72%`); every other token is masked.

The next round samples from the updated policy. At inference the model is decoded as usual: no priming prefix, no confidence elicitation, no early exit.

## Results

Average accuracy and token reduction over AIME 2025, GSM8K, GPQA-Diamond, LiveCodeBench and HumanEval (16 samples per problem). See the [paper](https://arxiv.org/abs/2609.31619) for per-benchmark results and comparisons with DEER, length-penalty RL and On-Policy SFT.

| Model | Base Acc. | ConfSFT Acc. | Token reduction |
|---|:---:|:---:|:---:|
| Llama-3.1-Nemotron-Nano-8B | 64.1 | 65.2 | **11.1%** |
| Gemma-4-E2B | 60.8 | 60.1 | **10.3%** |
| Qwen3-4B | 69.4 | 69.5 | **19.2%** |
| gpt-oss-20b (LoRA) | 71.4 | 70.8 | **11.1%** |

The choice of decision point is flexible. On Gemma-4-E2B, ConfSFT stays effective when `Wait` is replaced by paragraph breaks or by fixed 128-token intervals:

| Decision points (Gemma-4-E2B) | Avg. Acc. | Token reduction |
|---|:---:|:---:|
| `Wait` | 60.1 | 10.3% |
| Paragraph breaks (`\n\n`) | 60.5 | 8.4% |
| Every 128 tokens | 59.9 | 10.2% |

## Released models

All checkpoints are in the [ConfSFT collection](https://huggingface.co/collections/sudoparsa/confsft-6acfb5535250e9c07ae0727d) on Hugging Face.

| Checkpoint | Base model | Decision points | Round |
|---|---|---|:---:|
| [ConfSFT-Llama-3.1-Nemotron-Nano-8B](https://huggingface.co/sudoparsa/ConfSFT-Llama-3.1-Nemotron-Nano-8B) | `nvidia/Llama-3.1-Nemotron-Nano-8B-v1` | `Wait` | 4 |
| [ConfSFT-Qwen3-4B](https://huggingface.co/sudoparsa/ConfSFT-Qwen3-4B) | `Qwen/Qwen3-4B` | `Wait` | 4 |
| [ConfSFT-Gemma-4-E2B-Wait](https://huggingface.co/sudoparsa/ConfSFT-Gemma-4-E2B-Wait) | `google/gemma-4-E2B-it` | `Wait` | 3 |
| [ConfSFT-Gemma-4-E2B-Paragraph](https://huggingface.co/sudoparsa/ConfSFT-Gemma-4-E2B-Paragraph) | `google/gemma-4-E2B-it` | `\n\n` | 5 |
| [ConfSFT-Gemma-4-E2B-Fixed128](https://huggingface.co/sudoparsa/ConfSFT-Gemma-4-E2B-Fixed128) | `google/gemma-4-E2B-it` | every 128 tokens | 4 |
| [ConfSFT-gpt-oss-20b](https://huggingface.co/sudoparsa/ConfSFT-gpt-oss-20b) (LoRA adapter) | `openai/gpt-oss-20b` | `Wait` | 1 |

The collection also includes our On-Policy SFT baseline reproductions (`OPSFT-*`).

## Installation

Requires Python 3.10+.

```bash
git clone https://github.com/sudoparsa/ConfSFT.git
cd ConfSFT
python -m venv .venv && source .venv/bin/activate
pip install -e .            # add [lora], [vllm] or [wandb] for optional features
```

We tested with `torch 2.8`, `transformers 5.8.1` and `accelerate 1.10.1`. Gemma-4 requires a `transformers` release with Gemma-4 support.

## Data

Training uses AIME 2000–2023 (695 problems). AIME 2024 (30 problems) is held out for validation and checkpoint selection. Download both files into `data/aime/`:

```bash
hf download di-zhang-fdu/AIME_1983_2024 AIME_Dataset_1983_2024.csv --repo-type dataset --local-dir data/aime
hf download Maxwell-Jia/AIME_2024 aime_2024_problems.parquet --repo-type dataset --local-dir data/aime
```

The training set is shuffled once (seed 42) and split into disjoint groups. Round *r* trains on group *r*, so every round sees fresh problems.

## Training

Each run takes a single JSON config, launched with `accelerate` (full-parameter FSDP, bf16). `output_dir` is read from the config.

```bash
accelerate launch --config_file configs/accelerate_fsdp_<family>.yaml -m confsft.train configs/<run>.json
```

| Run | Config | Accelerate config | LR | Problems / round |
|---|---|---|:---:|:---:|
| Nemotron-Nano-8B | `nemotron_nano_8b.json` | `accelerate_fsdp_nemotron.yaml` | 1e-6 | 87 |
| Qwen3-4B | `qwen3_4b.json` | `accelerate_fsdp_qwen.yaml` | 1e-6 | 87 |
| Gemma-4-E2B, `Wait` | `gemma4_e2b_wait.json` | `accelerate_fsdp_gemma.yaml` | 2e-6 | 87 |
| Gemma-4-E2B, paragraph breaks | `gemma4_e2b_paragraph.json` | `accelerate_fsdp_gemma.yaml` | 1e-6 | ~4 |
| Gemma-4-E2B, every 128 tokens | `gemma4_e2b_fixed128.json` | `accelerate_fsdp_gemma.yaml` | 1e-6 | ~8 |

For example, to train the main Gemma model:

```bash
accelerate launch --config_file configs/accelerate_fsdp_gemma.yaml \
  -m confsft.train configs/gemma4_e2b_wait.json
```

Set `num_processes` in the accelerate config to match your setup. The per-device batch size stays 1, with 4 gradient-accumulation steps.

**Outputs.** Each round writes a checkpoint to `<output_dir>/checkpoints/epoch-<round>/` and appends validation accuracy and length on AIME 2024 to `<output_dir>/metrics.jsonl`. With `"resume": true`, an interrupted run continues from the latest completed round. We report the round with the best validation trade-off (see [Released models](#released-models)).

### Key config options

| Option | Meaning |
|---|---|
| `anchor_regex` | Regex marking decision points (default `\bWait\b`; `\n\n` for paragraph breaks). |
| `anchor_every_n_tokens` | If set, place a decision point every *N* completion tokens instead of using `anchor_regex`. |
| `max_supervised_waits_per_rollout` | Cap on decision points per trajectory (*M* = 32), spread evenly across it. |
| `think_end_marker` | End-of-thinking marker. Only decision points before it are used (`</think>` for Nemotron/Qwen, `<channel\|>` for Gemma). |
| `bucket_scheme` | Label grid. `percent_50` is the *K* = 50 grid used in the paper. |
| `num_groups`, `max_train_groups` | Number of problem groups, and how many rounds to run. |
| `confidence_source` | Label signal: `trial_prob` (ConfSFT), `position`, or `binary_correct` (ablations). |
| `shuffle_buckets` | Randomly permute labels across examples (shuffled-confidence ablation). |

**Ablations.** The supervision-signal ablations in the paper reuse a ConfSFT config and change only the label: set `confidence_source` to `position` or `binary_correct`, or set `shuffle_buckets: true`.

**Gemma note.** Check that `fsdp_transformer_layer_cls_to_wrap` in `configs/accelerate_fsdp_gemma.yaml` matches the decoder class in your `transformers` install (`Gemma4TextDecoderLayer`).

## Inference

ConfSFT models are standard causal LMs, so use them exactly like their base models. Here is an example with 🤗 Transformers:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "sudoparsa/ConfSFT-Qwen3-4B"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, dtype="bfloat16", device_map="auto")

problem = "Find the number of positive integers n <= 100 such that n^2 + n is divisible by 6."
messages = [{
    "role": "user",
    "content": f"{problem}\n\nPlease reason step by step, and put your final answer within \\boxed{{}}.",
}]
inputs = tokenizer.apply_chat_template(
    messages, add_generation_prompt=True, enable_thinking=True,
    return_tensors="pt", return_dict=True,
).to(model.device)

output = model.generate(**inputs, max_new_tokens=16384, do_sample=True,
                        temperature=0.6, top_p=0.95, top_k=20)
print(tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

Decoding settings used in the paper:

| Model | Thinking mode | Temperature | top-p | top-k | Max new tokens |
|---|---|:---:|:---:|:---:|:---:|
| Nemotron-Nano-8B | system prompt `detailed thinking on` | 0.6 | 0.95 | 20 | 16,384 |
| Qwen3-4B | `enable_thinking=True` | 0.6 | 0.95 | 20 | 16,384 |
| Gemma-4-E2B | `enable_thinking=True` | 1.0 | 0.95 | 64 | 16,384 |
| gpt-oss-20b | `Reasoning: medium` | 1.0 | 1.0 | 40 | 8,192 |

The gpt-oss-20b checkpoint is a LoRA adapter. Load `openai/gpt-oss-20b` first, then apply the adapter with `peft.PeftModel.from_pretrained`.

## Code structure

```
confsft/
├── train.py        # iterative on-policy rounds (entry point: python -m confsft.train CONFIG)
├── rollouts.py     # reasoning rollouts and decision-point selection
├── confidence.py   # trial-answer confidence c_t (geometric mean of answer-token probabilities)
├── sft.py          # training sequences, label grid, loss mask, fixed-interval anchors
├── prompts.py      # reasoning prompt, answer-elicitation prompt, priming prefix
├── data.py         # AIME train/validation split and grouping
├── metrics.py      # per-round accuracy, length and calibration metrics
└── plotting.py     # per-round plots
configs/            # run configs (JSON) and accelerate FSDP configs (YAML)
```

## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{hosseini2027learning,
  title     = {Learning to Stop without Learning to Stop: Self-Supervised Confidence Training Improves Reasoning Efficiency},
  author    = {Hosseini, Parsa and Tigalappanavara, Akasha and Nawathe, Sumit and Fan, Chenrui and Basu, Sourya and Winata, Genta Indra and Das, Anirban and Feizi, Soheil and Chitsazan, Nima},
  booktitle = {The Fifteenth International Conference on Learning Representations},
  year      = {2027},
  url       = {https://arxiv.org/abs/2609.31619}
}
```

## License

This code is released under the [MIT License](LICENSE). Released model weights follow the licenses of their respective base models.
