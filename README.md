# Cairn `Motif-4B` Thinking (`CAIRN-TR-2026-05`)

> **Next-generation Apache-2.0 local reasoning assistant on [`Qwen/Qwen3.5-4B`](https://huggingface.co/Qwen/Qwen3.5-4B), engineered directly from the lessons of our honest post-mortem [`CAIRN-TR-2026-03B`](https://huggingface.co/CairnLab/motif-rust-3b/blob/main/POSTMORTEM_PAPER.md).**

[![Lab](https://img.shields.io/badge/Lab-Cairn%20AI-111111?style=flat-square)](https://cairnlab.cv)
[![Hub](https://img.shields.io/badge/Hugging%20Face-CairnLab-FFD21E?style=flat-square)](https://huggingface.co/CairnLab)
[![Base](https://img.shields.io/badge/Base-Qwen3.5--4B%20(Apache--2.0)-2563EB?style=flat-square)](https://huggingface.co/Qwen/Qwen3.5-4B)
[![License](https://img.shields.io/badge/License-Apache--2.0-blue?style=flat-square)](LICENSE)

## Why `Motif-4B` Exists (Every Lesson from `CAIRN-TR-2026-03B` Built Into Code)

In [`CAIRN-TR-2026-03B`](https://huggingface.co/CairnLab/motif-rust-3b/blob/main/POSTMORTEM_PAPER.md), we proved why narrow, non-thinking `3B` post-training (`Motif-Rust-3B v1` & `v2`) hits a hard wall on complex Systems code and degrades into lazy stubs (`// Add code here`) and identity amnesia in interactive chat. **`cairn-motif-4b`** eliminates all five failure modes by construction:

1. **Native `<think>...</think>` Apache-2.0 2026 Base (`Qwen/Qwen3.5-4B`):** `3:1` hybrid `24 × GatedDeltaNet + 8 × Partial-RoPE GQA` (`32 KiB/tok` KV cache → fits `4 GB VRAM` laptops in `Q4_K_M` `~2.7 GiB` under `llama.cpp b13559+`). Loaded text-only via `AutoModelForCausalLM` (skipping the 27-layer vision encoder) with **`target_modules="all-linear"`** so LoRA adapts **both** GatedDeltaNet and Full-Attention layers.
2. **Zero-Truncation 75 / 25 Frontier-Teacher `<think>` Dataset (`12k–20k` examples):**
   - **75% Reasoning & Code (`<think>`):** `KodCode/KodCode-V1-SFT-R1` (`r1_correctness=True` unit-test-verified coding `<think>`) + `HuggingFaceTB/smoltalk2` (`Mid/Llama_Nemotron_Post_Training_Dataset_reasoning_r1`).
   - **25% Anti-Amnesia Multi-Turn + RU/EN + Cairn Identity:** `smoltalk2` (`SFT/multi_turn_reasoning_if_think` + `SFT/smoltalk_multilingual8_Qwen3_32B_think`) + `Vikhrmodels/GrandMaster-PRO-MAX` (`ru`) + curated Cairn Identity & Zero-Stub Multi-Turn Web/Rust Craft Pack.
   - Examples exceeding `max_seq_len` are **skipped, never truncated** inside `</think>`.
3. **Deterministic Anti-Stub Gate (`src/motif_4b/anti_stub.py`):** Rejects `// TODO`, `// Add code here`, `// Добавьте код ... здесь`, `unimplemented!()`, empty JS functions, and upstream vendor identity leaks (`Alibaba Cloud` / `I am Qwen`) in both data filtering and evaluation.
4. **Stage 2 — On-Policy Self-Distillation with Reflective Masking (`OPSD + ROSD`, `src/motif_4b/opsd.py`):** Uses the **exact same 4B weights** as both student $\pi_S(y \mid x)$ and privileged teacher $\pi_T(y \mid x, h)$ (conditioned on verified reference trace $h$), giving dense per-token reverse-KL feedback inside a single 16 GB GPU while ROSD reflective masking preserves healthy backtracking inside `<think>`.
5. **Hard Blind Gate vs Thinking Base (`scripts/eval_motif_4b.py`):** Every checkpoint must beat **base `Qwen/Qwen3.5-4B` with `<think>` enabled (`4096` token budget)** on multi-turn anti-stub preservation, identity/honesty, [`cairn-motif-ui`](https://github.com/Cairn-Artificial-intelligence/cairn-motif-ui) (Chrome Playwright), and [`cairn-motif-rust`](https://github.com/Cairn-Artificial-intelligence/cairn-motif-rust) (`rustc`/`clippy`).

## Quickstart

```bash
# 1. Verify anti-stub gate, Qwen3.5 chat_template parity, dataset blender, and OPSD gradients locally
PYTHONPATH=src pytest -v

# 2. Stream & build the 75/25 12k Frontier-Teacher <think> dataset
python scripts/build_thinking_dataset.py --total-examples 12000 --out-dir data/motif_4b_think_12k

# 3. Stage 1: Thinking SFT on Qwen/Qwen3.5-4B (text-only + all-linear LoRA across GatedDeltaNet & GQA)
python scripts/train_sft_qwen35.py --model Qwen/Qwen3.5-4B --train-jsonl data/motif_4b_think_12k/motif_4b_train.jsonl --load-in-4bit --max-seq-len 4096 --max-steps 600

# 4. Stage 2: On-Policy Self-Distillation (OPSD + ROSD Reflective Masking)
python scripts/train_opsd_qwen35.py --model Qwen/Qwen3.5-4B --init-adapter runs/motif_4b_sft/adapter_final --train-jsonl data/motif_4b_think_12k/motif_4b_train.jsonl --load-in-4bit --steps 80

# 5. Honest Blind Evaluation WITH <think> enabled (4096 tok)
python scripts/eval_motif_4b.py --model Qwen/Qwen3.5-4B --adapter-path runs/motif_4b_opsd/adapter_final --alias Motif-4B --use-cairn-system
```
