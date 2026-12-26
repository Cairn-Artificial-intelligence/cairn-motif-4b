#!/usr/bin/env python3
"""Stage 1: Frontier-Teacher `<think>` SFT for Cairn Motif-4B (`Qwen/Qwen3.5-4B`, Apache-2.0).

Key architecture-verified engineering rules for `Qwen/Qwen3.5-4B`:
1. Loads text-only `AutoModelForCausalLM` (`Qwen3_5ForCausalLM`) so the 27-layer vision tower
   does not consume GPU VRAM during text/code/reasoning post-training.
2. Uses `target_modules="all-linear"` (LoRA r=32/64, alpha=64/128) to adapt ALL 24 GatedDeltaNet
   `linear_attention` blocks AND all 8 `full_attention` GQA blocks AND SwiGLU MLPs.
3. Exact assistant-only cross-entropy loss using `Qwen/Qwen3.5-4B`'s native `chat_template.jinja`
   (trains on complete `<think>\n...\n</think>\n\n<answer><|im_end|>`, skips any example that would
   truncate `</think>` beyond `--max-seq-len`).
4. Optional `--load-in-4bit` (NF4 QLoRA for 15 GB T4 at `max_seq_len=4096`) or native bf16/fp16.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("USE_HUB_KERNELS", "NO")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from motif_4b.anti_stub import format_qwen35_messages_for_sft
from motif_4b.chunked_loss import chunked_sft_loss_and_backward
from motif_4b.precision import (
    check_finite_grad_norm,
    has_native_bf16,
    resolve_qwen35_train_dtype,
    single_gpu_device_map,
)


def encode_qwen35_sft_record(
    tokenizer: Any,
    record: dict[str, Any],
    max_seq_len: int,
) -> tuple[list[int], list[int]] | None:
    """Encode a validated conversation into `(input_ids, labels)` with prompt masked as `-100`.

    Strictly rejects examples whose length exceeds `max_seq_len` so we NEVER slice inside `</think>`.
    """
    msgs = record.get("messages")
    if not isinstance(msgs, list) or len(msgs) < 2:
        return None
    has_think = bool(record.get("has_think", True))
    prompt_text, full_text = format_qwen35_messages_for_sft(tokenizer, msgs, enable_thinking=has_think)
    p_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    f_ids = tokenizer.encode(full_text, add_special_tokens=False)
    # Guard against BPE edge-merging across prompt/assistant boundary
    p_len = 0
    limit = min(len(p_ids), len(f_ids))
    while p_len < limit and p_ids[p_len] == f_ids[p_len]:
        p_len += 1
    if len(f_ids) > max_seq_len or len(f_ids) <= p_len + 4 or p_len == 0:
        return None
    labels = [-100] * p_len + list(f_ids[p_len:])
    return f_ids, labels


def load_qwen35_text_model(
    model_id: str,
    *,
    load_in_4bit: bool = False,
    lora_r: int = 32,
    lora_alpha: int = 64,
    init_adapter: str | None = None,
) -> tuple[Any, Any]:
    """Load text-only `Qwen/Qwen3.5-4B` (`AutoModelForCausalLM`) + `all-linear` LoRA adapter."""
    import torch
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    use_bf16 = has_native_bf16()
    compute_dtype, use_grad_scaler = resolve_qwen35_train_dtype()
    dev_map = single_gpu_device_map()
    print(
        f"[precision] native_bf16={use_bf16} compute_dtype={compute_dtype} "
        f"grad_scaler={use_grad_scaler} load_in_4bit={load_in_4bit} device_map={dev_map}",
        flush=True,
    )

    model_kwargs: dict[str, Any] = {
        "device_map": dev_map,
        "trust_remote_code": True,
        "low_cpu_mem_usage": True,
    }
    if load_in_4bit:
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
    else:
        model_kwargs["torch_dtype"] = compute_dtype

    try:
        base = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)
    except ValueError:
        from transformers import AutoModelForImageTextToText

        base = AutoModelForImageTextToText.from_pretrained(model_id, **model_kwargs)
    if hasattr(base, "config"):
        base.config.use_cache = False

    if load_in_4bit:
        base = prepare_model_for_kbit_training(
            base,
            use_gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )
    else:
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    if init_adapter:
        model = PeftModel.from_pretrained(base, init_adapter, is_trainable=True)
    else:
        lora_cfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=0.05,
            bias="none",
            task_type=TaskType.CAUSAL_LM,
            target_modules="all-linear",
        )
        model = get_peft_model(base, lora_cfg)

    for p in model.parameters():
        if p.requires_grad and p.dtype != torch.float32:
            p.data = p.data.float()
    return model, tok


def _cosine_lr(step: int, total_steps: int, warmup_steps: int, base_lr: float, min_ratio: float = 0.1) -> float:
    if step <= warmup_steps:
        return base_lr * max(step, 1) / max(warmup_steps, 1)
    prog = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
    return base_lr * (min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * prog)))


def main() -> int:
    p = argparse.ArgumentParser(description="Stage 1 Frontier-Teacher <think> SFT on Qwen/Qwen3.5-4B")
    p.add_argument("--model", default="Qwen/Qwen3.5-4B")
    p.add_argument("--train-jsonl", required=True, help="JSONL produced by scripts/build_thinking_dataset.py")
    p.add_argument("--val-jsonl", default="", help="Optional validation JSONL for perplexity logging")
    p.add_argument("--out-dir", default="runs/motif_4b_sft")
    p.add_argument("--init-adapter", default="")
    p.add_argument("--max-seq-len", type=int, default=4096)
    p.add_argument("--max-steps", type=int, default=600)
    p.add_argument("--micro-batch-size", type=int, default=1, help="Length-paired micro-batch size (2 gives ~1.8x T4 speedup)")
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=1.2e-4)
    p.add_argument("--lora-r", type=int, default=32)
    p.add_argument("--lora-alpha", type=int, default=64)
    p.add_argument("--save-every", type=int, default=200)
    p.add_argument("--max-wall-sec", type=float, default=0.0, help="Gracefully stop & save adapter_final after N seconds (0=unlimited)")
    p.add_argument("--load-in-4bit", action="store_true", help="Recommended on 15 GB T4 for max_seq_len=4096")
    p.add_argument("--auto-resume", action="store_true", help="Resume from latest adapter_step_XXXX in --out-dir if present")
    p.add_argument("--seed", type=int, default=1337)
    args = p.parse_args()

    import re
    import torch

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    start_step = 0
    resume_adapter = args.init_adapter or None
    if args.auto_resume:
        ckpts: list[tuple[int, Path]] = []
        for child in out_dir.iterdir():
            if child.is_dir():
                m = re.fullmatch(r"adapter_step_(\d+)", child.name)
                if m and (child / "adapter_config.json").exists():
                    ckpts.append((int(m.group(1)), child))
        if ckpts:
            ckpts.sort(key=lambda x: x[0])
            start_step, ckpt_path = ckpts[-1]
            resume_adapter = str(ckpt_path)
            print(f"[resume] Found checkpoint step={start_step} -> {resume_adapter}", flush=True)

    model, tok = load_qwen35_text_model(
        args.model,
        load_in_4bit=args.load_in_4bit,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        init_adapter=resume_adapter,
    )
    model.print_trainable_parameters()

    raw_train = [json.loads(ln) for ln in Path(args.train_jsonl).read_text(encoding="utf-8").splitlines() if ln.strip()]
    encoded: list[tuple[list[int], list[int]]] = []
    skipped = 0
    for rec in raw_train:
        enc = encode_qwen35_sft_record(tok, rec, args.max_seq_len)
        if enc is None:
            skipped += 1
        else:
            encoded.append(enc)
    print(f"[sft] Encoded {len(encoded)}/{len(raw_train)} zero-truncation <think> sequences (skipped={skipped} > {args.max_seq_len} tok)", flush=True)
    if not encoded:
        raise RuntimeError("Zero encoded SFT samples! Increase --max-seq-len or inspect dataset.")

    trainable = [p for p in model.parameters() if p.requires_grad]
    if args.load_in_4bit:
        try:
            import bitsandbytes as bnb

            opt = bnb.optim.PagedAdamW8bit(trainable, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
            print("[opt] Using bitsandbytes PagedAdamW8bit for T4 VRAM safety.", flush=True)
        except Exception:
            opt = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    else:
        opt = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    warmup = max(10, int(args.max_steps * 0.06))
    dev = next(model.parameters()).device
    use_bf16 = has_native_bf16()
    amp_dtype, use_grad_scaler = resolve_qwen35_train_dtype()
    scaler = torch.amp.GradScaler("cuda", enabled=(dev.type == "cuda" and use_grad_scaler))
    print(
        f"[train] amp_dtype={amp_dtype} grad_scaler={scaler.is_enabled()} "
        f"native_bf16={use_bf16} device={dev}",
        flush=True,
    )

    t0 = time.perf_counter()
    metrics_path = out_dir / "sft_metrics.jsonl"
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    mb = max(1, int(args.micro_batch_size))

    def _build_epoch_batches() -> list[list[tuple[list[int], list[int]]]]:
        if mb == 1:
            items = list(encoded)
            random.shuffle(items)
            return [[it] for it in items]
        # Length-bucket into adjacent pairs/groups to minimize padding waste, then shuffle groups!
        by_len = sorted(encoded, key=lambda x: len(x[0]))
        groups = [by_len[i : i + mb] for i in range(0, len(by_len) - (len(by_len) % mb), mb)]
        random.shuffle(groups)
        return groups

    batches = _build_epoch_batches()
    b_idx = 0
    # Fast-forward deterministic batch iterator if resuming from an earlier checkpoint
    for _ in range(start_step * args.grad_accum):
        if b_idx >= len(batches):
            batches = _build_epoch_batches()
            b_idx = 0
        b_idx += 1

    model.train()
    metrics_mode = "a" if (start_step > 0 and metrics_path.exists()) else "w"
    steps_done = 0
    finite_grad_steps = 0
    skipped_grad_steps = 0
    nan_streak = 0
    last_gnorm: float | None = None
    last_loss: float | None = None
    last_peak_mb = 0.0
    stopped_by_wall_cap = False
    with metrics_path.open(metrics_mode, encoding="utf-8") as mf:
        for step in range(start_step + 1, args.max_steps + 1):
            if step > start_step + 1 and args.max_wall_sec > 0 and (time.perf_counter() - t0) >= args.max_wall_sec:
                stopped_by_wall_cap = True
                print(
                    f"[wall-cap] Reached max_wall_sec={args.max_wall_sec:.0f}s at step={step - 1}; saving adapter_final cleanly.",
                    flush=True,
                )
                break
            lr_now = _cosine_lr(step, args.max_steps, warmup, args.lr)
            for pg in opt.param_groups:
                pg["lr"] = lr_now

            opt.zero_grad(set_to_none=True)
            acc_loss = 0.0
            tok_count = 0
            for _ in range(args.grad_accum):
                if b_idx >= len(batches):
                    batches = _build_epoch_batches()
                    b_idx = 0
                grp = batches[b_idx]
                b_idx += 1
                max_l = max(len(x[0]) for x in grp)
                padded_ids: list[list[int]] = []
                padded_lbl: list[list[int]] = []
                padded_mask: list[list[int]] = []
                for ids, lbl in grp:
                    pad_n = max_l - len(ids)
                    padded_ids.append(ids + [pad_id] * pad_n)
                    padded_lbl.append(lbl + [-100] * pad_n)
                    padded_mask.append([1] * len(ids) + [0] * pad_n)
                    tok_count += len(ids)
                inp_t = torch.tensor(padded_ids, dtype=torch.long, device=dev)
                lbl_t = torch.tensor(padded_lbl, dtype=torch.long, device=dev)
                attn_t = torch.tensor(padded_mask, dtype=torch.long, device=dev) if mb > 1 else None
                acc_loss += chunked_sft_loss_and_backward(
                    model,
                    inp_t,
                    lbl_t,
                    attention_mask=attn_t,
                    grad_accum=args.grad_accum,
                    chunk_size=256,
                    amp_dtype=amp_dtype,
                    scaler=scaler,
                )
                del inp_t, lbl_t, attn_t

            if not math.isfinite(acc_loss):
                raise RuntimeError(f"Non-finite SFT loss {acc_loss!r} at step {step}")
            scaler.unscale_(opt)
            gnorm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
            nan_streak = check_finite_grad_norm(gnorm, nan_streak, step=step, stage="sft", max_streak=2)
            grad_applied = math.isfinite(gnorm)
            if grad_applied:
                scaler.step(opt)
                scaler.update()
                finite_grad_steps += 1
                last_gnorm = gnorm
            else:
                skipped_grad_steps += 1
                opt.zero_grad(set_to_none=True)
                print(
                    f"[warn] Skipping SFT optimizer step {step} due to non-finite gnorm={gnorm!r} "
                    f"(streak={nan_streak}/2).",
                    flush=True,
                )

            steps_done += 1
            last_loss = acc_loss
            peak_mb = round(torch.cuda.max_memory_allocated() / 1e6, 1) if torch.cuda.is_available() else 0.0
            last_peak_mb = peak_mb
            rec_m = {
                "step": step,
                "loss": round(acc_loss, 5),
                "lr": lr_now,
                "grad_norm": round(gnorm, 4) if grad_applied else None,
                "grad_applied": grad_applied,
                "tokens": tok_count,
                "peak_vram_mb": peak_mb,
                "elapsed_sec": round(time.perf_counter() - t0, 1),
            }
            mf.write(json.dumps(rec_m) + "\n")
            mf.flush()
            if step == 1 or step % 5 == 0 or step == args.max_steps:
                gnorm_str = f"{gnorm:.3f}" if grad_applied else str(gnorm)
                print(
                    f"[sft {step:04d}/{args.max_steps:04d}] loss={acc_loss:.4f} lr={lr_now:.2e} "
                    f"gnorm={gnorm_str} applied={grad_applied} toks={tok_count} vram={peak_mb:.0f}MB t={rec_m['elapsed_sec']:.1f}s",
                    flush=True,
                )

            if step % args.save_every == 0 or step == args.max_steps:
                ckpt = out_dir / f"adapter_step_{step:04d}"
                model.save_pretrained(ckpt)
                tok.save_pretrained(ckpt)
                print(f"[save] Checkpoint -> {ckpt}", flush=True)
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    final_dir = out_dir / "adapter_final"
    model.save_pretrained(final_dir)
    tok.save_pretrained(final_dir)
    elapsed_total = round(time.perf_counter() - t0, 1)
    summary = {
        "steps_done": steps_done,
        "finite_grad_steps": finite_grad_steps,
        "skipped_grad_steps": skipped_grad_steps,
        "last_gnorm": round(last_gnorm, 4) if last_gnorm is not None else None,
        "start_step": start_step,
        "target_max_steps": args.max_steps,
        "elapsed_sec": elapsed_total,
        "sec_per_step": round(elapsed_total / max(steps_done, 1), 2),
        "final_loss": round(last_loss, 5) if last_loss is not None else None,
        "peak_vram_mb": last_peak_mb,
        "amp_dtype": str(amp_dtype),
        "grad_scaler": scaler.is_enabled(),
        "native_bf16": use_bf16,
        "stopped_by_wall_cap": stopped_by_wall_cap,
    }
    (out_dir / "sft_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[done] Saved Motif-4B Stage 1 Thinking SFT adapter -> {final_dir} | {json.dumps(summary)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
