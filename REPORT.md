# `CAIRN-TR-2026-05`: `Motif-4B` Thinking (`Qwen/Qwen3.5-4B` + 75/25 Frontier `<think>` SFT + `OPSD`)

> **Status:** Pipeline & local test suite verified; ready for full-quota GPU baseline (`Qwen/Qwen3.5-4B` thinking @ `4096` tok) and Stage 1 → Stage 2 training.  
> **Organization:** [Cairn Artificial Intelligence](https://cairnlab.cv) · **License:** Apache-2.0  
> **Motivating Post-Mortem:** [`CAIRN-TR-2026-03B`](https://huggingface.co/CairnLab/motif-rust-3b/blob/main/POSTMORTEM_PAPER.md)

## 1. Architecture & Pre-Training GGUF Gate (Live Verified)
- **Base Model:** `Qwen/Qwen3.5-4B` (`Apache-2.0`, ungated, `3.47M` HF downloads).
- **Verified Topology (`config.json`):** `32` layers (`24 × linear_attention` GatedDeltaNet + `8 × full_attention` GQA, `4` KV heads, `hidden_size = 2560`, `tie_word_embeddings = true`, `32 KiB/tok` KV).
- **Critical PEFT Adaptation Rule:** Load via `AutoModelForCausalLM` (text-only `Qwen3_5ForCausalLM`, omitting the 27-layer vision encoder) and set `target_modules="all-linear"` to cover all GatedDeltaNet linear-attention projections + GQA + SwiGLU MLPs.
- **Native Thinking Template (`chat_template.jinja` verified):** Strips `<think>...</think>` on prior multi-turn assistant messages while keeping `<think>\n...\n</think>\n\n...` on the active turn.
- **Local Deployment Gate (`llama.cpp`):** Native `qwen35` support since `llama.cpp b7990` (verified compatible with local `b13559 CUDA 13.5`); `Q4_K_M` (`~2.7 GiB`) fits inside `4 GB VRAM` (`RTX 3050m`) with `Q8_0` KV cache.

## 2. Live-Verified 75 / 25 Open `<think>` Corpus
| Share | Source | Config / Split | Role |
|---:|---|---|---|
| 45% | `KodCode/KodCode-V1-SFT-R1` | `train` (`r1_correctness=True`) | Unit-test-verified DeepSeek-R1 `<think>` coding traces (`60%` `<= 4K` tok) |
| 30% | `HuggingFaceTB/smoltalk2` | `Mid/Llama_Nemotron_Post_Training_Dataset_reasoning_r1` | DeepSeek-R1 STEM/code/math `<think>` (median `~2.1K` tok) |
| 10% | `HuggingFaceTB/smoltalk2` | `SFT/multi_turn_reasoning_if_think` | Multi-turn instruction-following with `<think>` |
| 7% | `HuggingFaceTB/smoltalk2` | `SFT/smoltalk_multilingual8_Qwen3_32B_think` | 8-language (incl. Russian) `<think>` distilled from Qwen3-32B |
| 5% | `Vikhrmodels/GrandMaster-PRO-MAX` | `train` (`prompt_lang=ru`) | Native Russian multi-turn dialogue fluency |
| 3% | `cairn_identity_craft` | Curated RU+EN pack | Cairn AI identity, honesty, and zero-stub multi-turn code preservation |

## 3. Training & Verification Roadmap
1. **Baseline Run (Thinking Enabled @ `4096` tok):** Benchmark raw `Qwen/Qwen3.5-4B` on `eval_motif_4b.py` + `cairn-motif-ui` Playwright suite + blind `cairn-motif-rust` suites.
2. **Stage 1 (`train_sft_qwen35.py`):** `12,000` zero-truncation examples (`max_seq_len=4096`, `LoRA r=32`, `all-linear`, `600` optimizer steps).
3. **Stage 2 (`train_opsd_qwen35.py`):** `80+` steps of **On-Policy Self-Distillation (`OPSD`)** with ROSD reflective masking + anti-stub weighting.
4. **Stage 3 (`export_gguf_qwen35.py` + `RTX 3050m 4 GB` Gate):** Verify `Q4_K_M` Dedicated + Windows Shared VRAM (`0.0 MiB` swap), `Tokenization Parity`, and strict improvement over base `Qwen/Qwen3.5-4B` (thinking) before publishing `CairnLab/motif-4b`.
