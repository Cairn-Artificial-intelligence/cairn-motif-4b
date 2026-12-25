# `CAIRN-TR-2026-05`: `Motif-4B` Thinking (`Qwen/Qwen3.5-4B` + 75/25 Frontier `<think>` SFT + `OPSD`)

> **Status:** Local `RTX 3050m 4 GB` Pre-Training Gate & FP16/`Q4_K_M` Thinking Baselines COMPLETE; Colab T4 Stage 1 SFT (`40` steps) + Stage 2 `OPSD + ROSD` (`12` steps) actively running.  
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

## 3. Verified Pre-Training Hardware Gate & Base Thinking Baselines (`Qwen/Qwen3.5-4B`)

### 3.1 `RTX 3050m 4 GB` Hardware Gate (`unsloth/Qwen3.5-4B-GGUF` `Q4_K_M` `2.553 GiB`, `llama.cpp b13559 CUDA 13.5`)
| Profile | `-c` / KV | Peak Dedicated | Shared Δ (dGPU LUID) | `true_full_gpu` | Decode `tok/s` | Prefill `tok/s` |
|---|---|---:|---:|---|---:|---:|
| Standalone probe | `4096` / `Q8_0` | `3,492 MiB` (`+2,848`) | `87.2 MiB` | **True** | `35.27` | `209.29` |
| Standalone probe | `8192` / `Q8_0` | `3,709 MiB` (`+2,908`) | `86.0 MiB` | **True** | **`51.11`** | `106.16` |
| Concurrent headless Chrome (`Motif-UI`) | `8192` / `Q8_0` | `3,768 MiB` (`+2,772`) | `205.2 MiB` | False *(Chrome contention)* | `29.16` | — |

### 3.2 6-Probe Blind Thinking Retention (`FP16` vs `Q4_K_M`, NO System Prompt)
| Variant | Pass@1 | `QR_q` | `think_ok` | `stub_clean` | Key Failure Modes |
|---|---:|---:|---:|---:|---|
| `Base-Qwen3.5-4B-Thinking` (Colab T4 `FP16`) | **33.3%** (`2/6`) | — | **100.0%** | 100.0% | Fails RU/EN identity (Alibaba/Qwen); overthinks & truncates Flappy Bird (`4,096` tok); emits `unsafe` mention on Rust probe |
| `Qwen3.5-4B-Q4_K_M` (Local `RTX 3050m`, `37.2 tok/s`) | **33.3%** (`2/6`) | **100.0%** (`Δ=0.0 pp`) | 83.3% | 100.0% | Same identity/Flappy failures; Rust probe spent `6,979` chars inside `<think>` → `answer_chars=0` |

### 3.3 12-Task `cairn-motif-ui` Chrome Playwright Baseline (`Qwen3.5-4B-Q4_K_M`)
- **Raw:** `Pass@1 = 0.0%` (`0/12`), `TSC/Build = 33.3%`, `A11y = 0.0%`, `Behavior = 0.0%`, **`Mean Reward = 0.2250`** (`mean 4,039.2 / 4,096 tok`).
- **After `+R1` Compiler + Playwright Feedback:** `Pass = 0.0%`, **`TSC/Build/Runtime/Resp/WCAG/Anti-Slop = 66.7%` (`8/12`)**, `A11y = 50.0%`, `Behavior = 8.3%`, **`Mean Reward = 0.5625` (`+0.3375`, `2.5×`)**.

### 3.4 T4 Training Engineering Findings
- **Chunked LM-Head CE/OPSD (`src/motif_4b/chunked_loss.py`):** `Qwen3.5-4B`'s `248,320`-token vocabulary caused standard `F.cross_entropy` to allocate `~9 GiB` FP32 logits (OOM on 15 GB T4). Chunking only active assistant positions (`chunk_size=256`) cuts logits VRAM **`36×`** (`~250 MiB`, peak **`10.86 / 15.36 GiB`** with `micro_batch_size=2` + `PagedAdamW8bit`), mathematically exact (`< 1e-5` gradient parity, `7/7` pytest).
- **`fla-core` Triton `sm_75` Incompatibility:** Forward runs in `1.64s` on T4 `FP16`, but Triton backward hangs indefinitely on Turing (`sm_75`). Removed on T4; pure PyTorch + length-paired `micro_batch_size=2` runs stably at `~170–179s/step` (`loss 0.756 → 0.480` by step 20).

## 4. Training & Verification Roadmap
1. **Stage 1 (`train_sft_qwen35.py`):** Active Colab T4 run (`40` steps × eff_bs `8`, `--save-every 20`, `max_seq_len=2560`, `--load-in-4bit`); 12h Kaggle T4 runner (`runs/kaggle_motif_4b`) ready for `8,000` examples / `180` steps once weekly quota refreshes.
2. **Stage 2 (`train_opsd_qwen35.py`):** `12` Colab steps (`30` on Kaggle) of **On-Policy Self-Distillation (`OPSD`)** with ROSD reflective masking + anti-stub weighting.
3. **Stage 3 (`export_gguf_qwen35.py` + `RTX 3050m 4 GB` Gate):** Verify `Q4_K_M` Dedicated + Windows Shared VRAM, `Tokenization Parity`, and strict improvement over base `Qwen/Qwen3.5-4B` (thinking) before publishing `CairnLab/motif-4b`.
