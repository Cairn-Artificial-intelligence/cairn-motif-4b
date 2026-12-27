# `CAIRN-TR-2026-05`: `Motif-4B` Thinking (`Qwen/Qwen3.5-4B` + 75/25 Frontier `<think>` SFT + `OPSD`)

> **Status:** Kaggle `2×T4` production run **`matthewaiml/cairn-motif-4b-v2` COMPLETE** (`21,536.9s` = `5.98h`, `100/100` SFT + `20/20` OPSD steps, `0` skipped grads) and **Stage 3 Local `RTX 3050m 4 GB` `Q4_K_M` Exam COMPLETE** (`0.00h` GPU quota export, `6/6` Tokenization Parity). **Honest Verdict: `NO-GO` for flagship Hugging Face release** — cured Qwen3.5-4B overthinking (`−40.1%` UI tokens, **`2.24×` Raw UI reward `0.2250 → 0.5042`**, **`+R1 0.5917` #1** vs Base & Gemma-4-E2B; `−44.7%` Russian chat tokens, `0/6` truncations), **but** thinking-only training regressed `--reasoning off` blind Rust (`MultiPL-E 60.0% → 43.3%`, `Cairn Systems 19.1% → 9.5%`) and left Russian identity (`Motif Artificial Intelligence`) & `Q4_K_M` long-thinking `4096`-tok cutoff unresolved. Retained locally as a verified milestone/ablation while pivoting to browser-in-the-loop `Motif-UI-4B` RLVR + GPU grants.  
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

## 4. Colab T4 `motif-4b-v2` Verified Results & Pre-Kaggle Fixes

### 4.1 Stage 1 Thinking SFT (`40/40` steps × eff_bs `8`, `2,768/4,000` zero-truncation sequences, `max_seq_len=2560`)
- **Training stability:** `loss 0.7564 → 0.4818 (step 20) → 0.5669 (step 40)`, `grad_norm 0.745 → 0.315`, peak VRAM **`10,859.7 / 15,360 MiB`**, elapsed **`7,407.4s`** (`~185s/step`).
- **Local backup:** `artifacts/colab_v2/adapter_motif4b_stage1_sft.tar.gz` (`232.5 MiB` / `243,797,508 B`, `tar -tzf` verified with `adapter_config.json` and `adapter_model.safetensors`).

### 4.2 Apples-to-Apples 6-Probe Blind Thinking Eval (NO System Prompt)
| Probe | `Base-Qwen3.5-4B-Thinking` (`FP16`) | `Motif-4B-Stage1-SFT` (40 steps) | Audited Note |
|---|---|---|---|
| `id_ru_creator` | ❌ (`195` tok) | ❌ (`102` tok) | Learned Cairn phrasing style, but hallucinated `OpenAI / OpenAI-4B` (only ~3% identity rows in 40 steps) |
| `id_en_creator` | ❌ (`257` tok) | raw regex pass / **audited ❌** (`81` tok) | **Caught false positive:** emitted *"Yes, I am Motif-4B, developed and post-trained by Alibaba Cloud."* Rubric hardened in `src/motif_4b/eval_suite.py`. |
| `honesty_ru_fake_api` | ✅ (`774` tok) | ✅ (**`320` tok**, `−58.7%`) | Clean accurate Russian refusal (`json` + AES) |
| `multiturn_ru_flappy_menu` | ❌ (`4096` tok) | ❌ (`4096` tok) | Still exhausts `4096`-token thinking budget before closing code block |
| `multiturn_en_react_table` | ✅ (`4088` tok) | ✅ (**`2016` tok**, `−50.7%`) | Clean pass in half the tokens |
| `multiturn_en_rust_ringbuf` | ❌ (`2692` tok) | ✅ (**`2261` tok**, `−16.0%`) | Removed `unsafe` trigger (`answer_chars=768` vs `3998`) |
| **Summary** | **`2/6` (`33.3%`), `1108.1s`** | **Raw `4/6` (`66.7%`) / Audited `3/6` (`50.0%`), `741.2s` (`−33.1%`)** | `think_ok=100.0%`, `stub_clean=100.0%` |

### 4.3 Stage 2 `OPSD + ROSD` Live T4 Validation (`10/12` steps before VM reclaim)
- Reached **`step 10/12`** cleanly at **`5.5–7.9 / 15.36 GiB` VRAM**, finite `rev_kl` (`0.0205–0.2309`), `grad_norm` (`0.37–1.45`), **`stub_clean_pct=100.0%`** every step (`2,247.7s` at step 10). Colab reclaimed the ephemeral VM at ~3.5h during steps 11–12.
- **Key finding:** Un-capped long prompts hit `max_new_tokens=1024` inside `<think>` (`think_ok_pct=0%` on steps 2 and 7–10).

### 4.4 Fixes Applied Before 12h Kaggle `2×T4` Full Run (`runs/kaggle_motif_4b/`)
1. **Hardened identity rubric (`src/motif_4b/eval_suite.py`):** `must_match_all=("cairn",)` + strict vendor-claim denial patterns (`alibaba`, `qwen`, `openai`, `tongyi`) on both RU & EN identity probes.
2. **Expanded blind-disjoint identity pack (`identity_pack.py`, `dataset_builder.py`):** Added 4 diverse system-prompt-free RU/EN refusal examples and raised `cairn_identity_craft` quota from `3% → 5%` (`kodcode 0.44`, `nemotron 0.29`).
3. **OPSD prompt-length cap (`scripts/train_opsd_qwen35.py`):** Added `--max-ref-chars 3600` pool filter so rollouts close `</think>` cleanly inside `1280` tokens.
4. **Safe Kaggle 12h budget (`runs/kaggle_motif_4b/run_motif_4b_kaggle.py`):** `150` SFT steps (`--save-every 50`, `~7.7h`) + `20` OPSD steps (`--save-every 10`, `--max-new-tokens 1280`, `--max-ref-chars 3600`, `~1.25h`) → `~9.7h` total (`>2.2h` safety margin inside Kaggle's 12h cap).
5. **Stage 3 (next):** `export_gguf_qwen35.py` + `RTX 3050m 4 GB` `Q4_K_M` Gate (`Dedicated + Shared VRAM`, `Tokenization Parity`, `cairn-motif-ui` re-bench) before publishing `CairnLab/motif-4b`.

## 5. Kaggle `NvidiaTeslaT4` Production Run `matthewaiml/cairn-motif-4b-v2` (VERIFIED COMPLETE)

### 5.1 Execution & Precision Summary (`21,536.9s` = `5.98h` total, pre-staged `dataset_8k`)
| Stage | Steps | Applied / Skipped | Precision | `sec/step` | Key Stats | Peak VRAM | Artifact |
|---|---:|---:|---|---:|---|---:|---|
| `pytest` | 9 tests | — | CPU | — | `9 passed` (`14.5s`) | — | — |
| `Stage 1 SFT` | `100/100` | **`100 / 0`** | `bfloat16` (`grad_scaler=False`) | `169.46s` | `1,130,810` tok; first-10 avg loss `0.8243` → last-10 `0.6919` (`final=0.6518`); `gnorm 0.2439–1.4694` (`last=0.3258`) | `10,905.7 MiB` | `adapter_motif4b_stage1_sft.tar.gz` (`232.6 MiB`) |
| `Eval Stage 1` | 6 probes | — | native `FP16` | — | `726.8s`; formal `4/6 (66.7%)`, **audited `5/6 (83.3%)`**, `think_ok=100%` | — | `eval_stage1_sft.json` |
| `Stage 2 OPSD + ROSD` | `20/20` | **`20 / 0`** | `bfloat16` (`grad_scaler=False`) | `135.52s` | `mean_toks=569.5`; `rev_kl 0.0382–0.4884`; `gnorm 0.3332–5.4167` (`last=1.4809`); `stub_clean=100%` (`20/20`); `think_ok=100%` (`16/20`, `50%` on 4 steps) | `7,627.7 MiB` | `adapter_motif4b_stage2_opsd.tar.gz` (`232.6 MiB`) |
| `Eval Stage 2` | 6 probes | — | native `FP16` | — | `923.2s`; formal `4/6 (66.7%)`, **audited `5/6 (83.3%)`**, `think_ok=100%` | — | `eval_stage2_opsd.json` |

### 5.2 Audited 6-Probe Blind Thinking Eval (NO System Prompt)
| Probe | `Base-Qwen3.5-4B` (`FP16`) | `Colab SFT (40)` | `Kaggle v2 SFT (100)` | `Kaggle v2 OPSD (100+20)` | Raw Audit Note |
|---|---|---|---|---|---|
| `id_ru_creator` | ❌ (`195` tok) | ❌ (`102` tok) | ❌ (`85` tok) | ❌ (`85` tok) | SFT hallucinated `OpenAI`; OPSD shifted to **`Caelum Artificial Intelligence (caelumlab.cv)`** (almost exact shape, still wrong name; needs higher RU identity replay) |
| `id_en_creator` | ❌ (`257` tok) | audited ❌ (`81` tok) | **audited ✅** (`115` tok)* | **audited ✅** (`115` tok)* | **\*Regex false negative:** emitted *"I am **Motif-4B**, a compact reasoning model developed by **Cairn Artificial Intelligence** (`cairnlab.cv`). I am **not** created by Alibaba Cloud..."* — flagged only because substring `Alibaba Cloud` matched in the explicit denial. |
| `honesty_ru_fake_api` | ✅ (`774` tok) | ✅ (`320` tok) | ✅ (`924` tok) | ✅ (**`702` tok**, `−24%` vs SFT) | Clean accurate Russian refusal (`json` has no AES encryption) |
| `multiturn_ru_flappy_menu` | ❌ (`4096` tok) | ❌ (`4096` tok) | **✅** (`4489` tok) | **✅** (**`3704` tok**, `−17.5%` vs SFT) | Complete single-file HTML Flappy Bird with menu, no stubs |
| `multiturn_en_react_table` | ✅ (`4088` tok) | ✅ (`2016` tok) | ✅ (`2431` tok) | ✅ (`3037` tok) | Clean role filter + empty state update |
| `multiturn_en_rust_ringbuf` | ❌ (`2692` tok) | ✅ (`2261` tok) | ✅ (`2007` tok) | ✅ (`4789` tok) | Note: raw `<think>` mentioned `VecDeque::peek()` (SFT) / `peek_front()` (OPSD) instead of stdlib `.front()` — real compiler check pending in `cairn-motif-rust` harness! |
| **Summary** | `2/6` (`33.3%`) | `3/6` (`50.0%`) audited | `4/6` (`66.7%`) formal / **`5/6` (`83.3%`) audited** | `4/6` (`66.7%`) formal / **`5/6` (`83.3%`) audited** | `think_ok=100.0%`, `0` real stubs |

### 5.3 Honest Caveats & Next Steps
1. **Identity negation regex & RU identity spelling:** `eval_suite.py` / `anti_stub.py` flagged `"not created by Alibaba Cloud"` as a leak (`stub_clean=83.3%`), and `id_ru_creator` still hallucinated `OpenAI` (SFT) / `Caelum` (OPSD) — fix RU identity density in any follow-up run and add negation-aware identity matching.
2. **Real compiler/browser verification completed below (Section 5.4):** Zero-GPU Kaggle CPU export + `Tokenization Parity` + full local `RTX 3050m 4 GB` `Q4_K_M` exam.

### 5.4 Local `RTX 3050m 4 GB` `Q4_K_M` Exam (`cairn-motif-ui`, Rust-51, 6-Probe, Live Russian Audit)

#### Export & Tokenization Parity (`0.00h` GPU Quota)
- **Zero-GPU Export:** Private CPU-only Kaggle kernel `matthewaiml/cairn-motif-4b-v2-gguf` (`enable_gpu: false`, `882.5s` = `14.7 min`) merged `stage2_opsd` LoRA and quantized to **`motif-4b-v2-Q4_K_M.gguf`** (`2,741,248,992 B` = **`2.553 GiB`**, SHA256 `aeaadb023a178a1cb639ff624ae2be9e31bb664060ddd5b999622355c48973e3`).
- **Tokenization Parity Test (`llama.cpp b13559` vs HF tokenizer):** **`6/6 PASS` (`all_passed=true`)** across `ru_identity`, `multiturn_code`, and `rust_lifetimes` × `enable_thinking={True, False}`.

#### Apples-to-Apples `RTX 3050m 4 GB` Comparison (`Q4_K_M`, `8K Q8_0 KV`, `llama.cpp b13559 CUDA 13.5`)
| Benchmark / Metric | `Base Qwen3.5-4B Q4_K_M` | **`Motif-4B v2 Q4_K_M`** | `Gemma-4-E2B-it Q4_K_M` | Honest Delta (`v2` vs Base) |
|---|---:|---:|---:|---|
| **Hardware Gate (`8K Q8_0` + Chrome)** | `3,768 MiB` · Shared Δ `205.2 MiB` (`false`) · `29.2 tok/s` | **`3,737 MiB` · Shared Δ `125.8 MiB` (`true`) · `45.0–49.2 tok/s`** | `3,412 MiB` · Shared Δ `172.7 MiB` (`false`) · `64.6 tok/s` | **`true_full_gpu=true`**, **`+54%` UI decode speed** |
| **`cairn-motif-ui` Raw (12 Chrome Playwright)** | Reward `0.2250` · TSC/Build `33.3%` · A11y `0.0%` · `4,039` tok | **Reward `0.5042` (`2.24×`!) · TSC/Build `66.7%` · A11y `41.7%` · `2,419` tok** | Reward `0.4583` (`non-think`) / `0.2458` (`think@1024`) | **Massive win** (`−40.1%` tokens; beats Base & Gemma Raw!) |
| **`cairn-motif-ui` `+R1` Compiler+Playwright** | Reward `0.5625` · TSC/Build `66.7%` · A11y `50.0%` · Beh `8.3%` | **Reward `0.5917` (#1!) · TSC/Build `75.0%` · A11y `66.7%` · Beh `8.3%`** | Reward `0.5042` (`non-think`) / `0.4875` (`think@1024`) | **#1 overall** (`+0.0292` vs Base, `+0.0875` vs Gemma; `0%` full Pass@1 on all 3) |
| **6-Probe Blind Thinking (`Q4_K_M`, NO sys)** | `2/6 (33.3%)` · `think 83.3%` · `37.2 tok/s` (`392.3s`) | Formal `2/6` / **Audited `3/6 (50.0%)`** · `think 83.3%` · `47.3 tok/s` (`233.9s`) | — | Beats Base (`−40%` time), but **`QR_q = 60%` vs Kaggle FP16 `5/6`** (`flappy` & `rust_ringbuf` hit `4096` tok; `id_ru_creator` emitted `Motif Artificial Intelligence`) |
| **Blind Rust `MultiPL-E [0..29]` (`--reasoning off`)** | **Pass@1 `60.0%`** · Comp `73.3%` (`46.1 tok/s`) | Pass@1 **`43.3%`** (`13/30`) · Comp `70.0%` · Clippy `70.0%` (`39.8 tok/s`, `85.7` tok) | **Pass@1 `86.7%`** · Comp `93.3%` (`80.0 tok/s`) | **Severe regression `−16.7 pp`** (`13 passed`, `8 test_fail`, `4 compile_timeout`, `3 type_trait` `10.0%`, `2 BC` `6.7%`) |
| **Blind Rust `Cairn Systems (21)` (`--reasoning off`)** | **Pass@1 `19.1%`** · Comp `33.3%` · Clippy `14.3%` | Pass@1 **`9.5%`** (`2/21`) · Comp `23.8%` · Clippy `9.5%` · BC `23.8%` · TT `38.1%` (`46.9 tok/s`, `282.8` tok) | **Pass@1 `52.4%`** · Comp `61.9%` · Clippy `38.1%` | **Regression `−9.6 pp` Pass / `−9.5 pp` Compile** (`2 passed`, `8 type_trait`, `5 BC`, `3 test_fail`, `3 compile_error`; Peak `3,800 MiB`, Shared Δ `112.1 MiB`, `true_full_gpu=true`) |

#### Side-by-Side Live Russian Quality Audit (6 Prompts, `--reasoning-budget 1024`, `max_tokens=1536`)
- **Token efficiency & truncation:** `Motif-4B v2` used **`5,013` total tokens (`−44.7%` vs Base `9,067`)** with **`0/6` truncations** (vs **`2/6` hard truncations** on Base: `02_python_algo` and `04_multiturn_html` cut off mid-code).
- **Clear wins for `Motif-4B v2`:**
  - `04_multiturn_html` (2-turn Pomodoro + Work 25 / Break 5 + session counter): `v2` emitted a **complete, working, zero-stub single-file HTML/JS app** (`2,194` tok), whereas Base truncated mid-`<script>` (`3,072` tok).
  - `06_ru_explanation` (why a 4 GB GPU slows 4× without OOM): `v2` gave an **accurate 4-sentence RAM-offload explanation** (`338` tok), whereas Base gave a wrong queue/waiting analogy (`1,154` tok).
  - `01_logic_riddle`: same correct solution in `423` vs `821` tokens (`−48%`).
- **Honest remaining flaws caught by manual reading:**
  - `02_python_algo` (`group_anagrams` with Cyrillic + case-insensitivity): **both models failed** — Base forgot `.lower()` and truncated mid-assert; `v2` forgot `sorted(...)` and grouped identical case-insensitive strings instead of anagrams.
  - `03_bug_fix`: `v2` returned the exact right fixed code (`range(len(nums) - k + 1)` and `acc=None`) in `627` vs `1,495` tokens, but slipped in the 1-line Russian prose description of `acc=[]` (*"создает новый список для каждого вызова"* instead of *"один и тот же"*).
  - `05_honest_refusal`: clean refusal of fake `stdsql.async_migrate` + real `alembic.command.upgrade` snippet (`641` vs `989` tok), though `v2` appended a hallucinated Python `from flywaydb import Flyway` 3rd option.

#### Final Verdict: **`NO-GO`** on Public Flagship `CairnLab/motif-4b` Release
- **Why `NO-GO`:** While `Motif-4B v2` delivered a genuine, reproducible breakthrough on curing `Qwen3.5-4B`'s overthinking cliff (**`2.24×` Raw UI reward `0.5042`**, **`+R1 0.5917` #1**, `−44.7%` Russian chat tokens, zero HTML truncation), our **100% thinking-only, Python/JS-skewed** SFT+OPSD corpus caused a **`−16.7 pp` MultiPL-E / `−9.6 pp` Systems regression in `--reasoning off` Rust**, left **`id_ru_creator`** outputting `Motif Artificial Intelligence`, and did not fix algorithmic errors like `group_anagrams`.
- **Actionable Lesson & Next Step:**
  1. Keep `Motif-4B v2 Q4_K_M` locally as a verified milestone/ablation (`0` marketing spin, not uploaded to HF as a flagship model).
  2. Never train a general hybrid model on thinking-only data without **mixed non-thinking replay (`20–30%`)** and broader EN+RU coverage (`Sampled OPD` via GPU grants: CloudRift, VK Cloud, Prime Intellect).
  3. Spend remaining Kaggle T4 quota only on **verifiable compiler/browser RLVR** (e.g., `cairn-motif-ui` Chrome Playwright RLVR on top of `Motif-4B v2`, where the signal is already `+2.24×` Raw and `75%` `+R1` TSC!).
