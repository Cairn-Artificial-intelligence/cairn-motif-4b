#!/usr/bin/env python3
"""Stage 2: On-Policy Self-Distillation (OPSD + ROSD Reflective Masking) for Cairn Motif-4B.

Why OPSD beats vanilla GRPO on 4B reasoning models under constrained GPU budgets:
- Same `Qwen/Qwen3.5-4B` weights serve BOTH student (`pi_student(y | x)`) and privileged teacher
  (`pi_teacher(y | x, h)` conditioned on a verified reference solution `h`) — zero extra 70B VRAM!
- Every single token of the student's own `<think>...</think>` + answer rollout gets dense per-token
  reverse-KL feedback instead of a single sparse binary reward at token 2000.
- Uses our verified batched `num_return_sequences=G` rollout engine (`3.7x` T4 speedup) +
  ROSD reflective masking (preserves healthy backtracking inside `<think>`) + deterministic anti-stub weighting.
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

from motif_4b.anti_stub import audit_code_stubs, parse_think_response
from motif_4b.chunked_loss import chunked_opsd_loss_and_backward, chunked_token_logprobs_no_grad
from motif_4b.opsd import (
    build_privileged_teacher_messages,
    build_reflective_opsd_mask,
)
from motif_4b.precision import (
    check_finite_grad_norm,
    has_native_bf16,
    resolve_qwen35_train_dtype,
)
from train_sft_qwen35 import load_qwen35_text_model


def _find_answer_start_token_idx(tokenizer: Any, resp_ids: list[int]) -> int:
    """Locate the token index right after `</think>` inside `resp_ids` (0 if absent)."""
    close_ids = tokenizer.encode("</think>", add_special_tokens=False)
    if not close_ids:
        return 0
    k = len(close_ids)
    for i in range(len(resp_ids) - k + 1):
        if resp_ids[i : i + k] == close_ids:
            return i + k
    return 0


def _forward_token_logprobs(
    model: Any,
    prompt_ids: list[int],
    resp_ids: list[int],
    *,
    requires_grad: bool,
    amp_dtype: Any,
) -> Any:
    """Compute exact per-token log-probabilities for `resp_ids` conditioned on `prompt_ids`."""
    import torch

    dev = next(model.parameters()).device
    p_len = len(prompt_ids)
    r_len = len(resp_ids)
    full = torch.tensor([prompt_ids + resp_ids], dtype=torch.long, device=dev)

    ctx = torch.enable_grad() if requires_grad else torch.no_grad()
    with ctx:
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=dev.type == "cuda"):
            out = model(input_ids=full, use_cache=False)
        slice_logits = out.logits[0, p_len - 1 : p_len - 1 + r_len, :].float()
        target = full[0, p_len : p_len + r_len]
        lp = torch.log_softmax(slice_logits, dim=-1).gather(1, target.unsqueeze(1)).squeeze(1)
    return lp


def main() -> int:
    p = argparse.ArgumentParser(description="Stage 2 On-Policy Self-Distillation (OPSD) on Qwen/Qwen3.5-4B")
    p.add_argument("--model", default="Qwen/Qwen3.5-4B")
    p.add_argument("--init-adapter", required=True, help="Stage 1 Thinking SFT LoRA adapter directory")
    p.add_argument("--train-jsonl", required=True, help="Verified prompt + reference solution JSONL")
    p.add_argument("--out-dir", default="runs/motif_4b_opsd")
    p.add_argument("--steps", type=int, default=80)
    p.add_argument("--group-size", type=int, default=2, help="Batched on-policy rollouts per prompt")
    p.add_argument("--max-new-tokens", type=int, default=1536)
    p.add_argument(
        "--max-ref-chars",
        type=int,
        default=3600,
        help="Prefer prompts whose reference response fits <= N chars so rollouts close </think> cleanly",
    )
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--lr", type=float, default=5e-6)
    p.add_argument("--think-keep-quantile", type=float, default=0.50, help="ROSD quantile inside <think>")
    p.add_argument("--load-in-4bit", action="store_true")
    p.add_argument("--save-every", type=int, default=20)
    p.add_argument("--max-wall-sec", type=float, default=0.0, help="Gracefully stop & save adapter_final after N seconds (0=unlimited)")
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()

    import torch

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model, tok = load_qwen35_text_model(
        args.model,
        load_in_4bit=args.load_in_4bit,
        init_adapter=args.init_adapter,
    )
    dev = next(model.parameters()).device
    use_bf16 = has_native_bf16()
    amp_dtype, use_grad_scaler = resolve_qwen35_train_dtype()
    eos_id = tok.eos_token_id
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else eos_id

    rows = [json.loads(ln) for ln in Path(args.train_jsonl).read_text(encoding="utf-8").splitlines() if ln.strip()]
    # Filter to examples with substantial assistant reference trace
    pool = [r for r in rows if isinstance(r.get("messages"), list) and len(r["messages"]) >= 2 and r["messages"][-1]["role"] == "assistant"]
    if not pool:
        raise RuntimeError("Empty OPSD training pool.")

    short_pool = [r for r in pool if len(r["messages"][-1]["content"]) <= args.max_ref_chars]
    if short_pool:
        pool = short_pool
        print(
            f"[opsd] Filtered pool to {len(pool)}/{len(rows)} prompts with ref <= {args.max_ref_chars} chars.",
            flush=True,
        )

    trainable = [p for p in model.parameters() if p.requires_grad]
    if args.load_in_4bit:
        try:
            import bitsandbytes as bnb

            opt = bnb.optim.PagedAdamW8bit(trainable, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
        except Exception:
            opt = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    else:
        opt = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=(dev.type == "cuda" and use_grad_scaler))
    print(
        f"[opsd] amp_dtype={amp_dtype} grad_scaler={scaler.is_enabled()} "
        f"native_bf16={use_bf16} device={dev}",
        flush=True,
    )

    # Separate priority pool (Cairn craft + multi-turn) so OPSD actively polishes multi-turn zero-stub habits
    priority_pool = [r for r in pool if str(r.get("source", "")).startswith("cairn_") or len(r["messages"]) >= 4]
    t0 = time.perf_counter()
    metrics_path = out_dir / "opsd_metrics.jsonl"
    steps_done = 0
    finite_grad_steps = 0
    skipped_grad_steps = 0
    nan_streak = 0
    last_gnorm: float | None = None
    stopped_by_wall_cap = False

    with metrics_path.open("w", encoding="utf-8") as mf:
        for step in range(1, args.steps + 1):
            if step > 1 and args.max_wall_sec > 0 and (time.perf_counter() - t0) >= args.max_wall_sec:
                stopped_by_wall_cap = True
                print(
                    f"[wall-cap] Reached max_wall_sec={args.max_wall_sec:.0f}s at step={step - 1}; saving adapter_final cleanly.",
                    flush=True,
                )
                break
            if priority_pool and random.random() < 0.25:
                sample = random.choice(priority_pool)
            else:
                sample = random.choice(pool)
            student_msgs = sample["messages"][:-1]
            reference_text = sample["messages"][-1]["content"][:7000]
            teacher_msgs = build_privileged_teacher_messages(student_msgs, reference_text)

            student_prompt = tok.apply_chat_template(
                student_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True
            )
            teacher_prompt = tok.apply_chat_template(
                teacher_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True
            )
            s_p_ids = tok.encode(student_prompt, add_special_tokens=False)
            t_p_ids = tok.encode(teacher_prompt, add_special_tokens=False)

            # 1. Batched on-policy rollout from student policy (disable grad ckpt so KV/conv cache runs fast!)
            model.eval()
            if hasattr(model, "gradient_checkpointing_disable"):
                model.gradient_checkpointing_disable()
            if hasattr(model, "config"):
                model.config.use_cache = True
            inp = torch.tensor([s_p_ids], dtype=torch.long, device=dev)
            attn = torch.ones_like(inp)
            with torch.no_grad():
                seqs = model.generate(
                    input_ids=inp,
                    attention_mask=attn,
                    num_return_sequences=args.group_size,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=True,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    pad_token_id=pad_id,
                    eos_token_id=eos_id,
                    use_cache=True,
                )
            seqs_cpu = seqs.detach().cpu()
            del seqs, inp, attn

            rollouts: list[list[int]] = []
            ver_weights: list[float] = []
            stub_clean_count = 0
            think_ok_count = 0
            for r_idx in range(seqs_cpu.shape[0]):
                gen_ids = seqs_cpu[r_idx, len(s_p_ids) :].tolist()
                if eos_id is not None and eos_id in gen_ids:
                    gen_ids = gen_ids[: gen_ids.index(eos_id) + 1]
                if not gen_ids:
                    continue
                txt = "<think>\n" + tok.decode(gen_ids, skip_special_tokens=True)
                parsed = parse_think_response(txt)
                stub = audit_code_stubs(txt)
                think_ok = bool(parsed.has_think_close and len(parsed.answer) > 0)
                stub_clean_count += int(stub.clean)
                think_ok_count += int(think_ok)
                # Strongest teacher correction when student had a stub or unclosed </think>; gentler when clean!
                w = 1.25 if (not stub.clean or not think_ok) else 0.75
                rollouts.append(gen_ids)
                ver_weights.append(w)

            if not rollouts:
                continue

            # 2. Compute old student logprobs + privileged teacher logprobs (no-grad, chunked LM-head!)
            old_lps: list[Any] = []
            teacher_lps: list[Any] = []
            ans_starts: list[int] = []
            for r_ids in rollouts:
                old_lp = chunked_token_logprobs_no_grad(model, s_p_ids, r_ids, chunk_size=256, amp_dtype=amp_dtype)
                t_lp = chunked_token_logprobs_no_grad(model, t_p_ids, r_ids, chunk_size=256, amp_dtype=amp_dtype)
                old_lps.append(old_lp.detach())
                teacher_lps.append(t_lp.detach())
                ans_starts.append(_find_answer_start_token_idx(tok, r_ids))

            # 3. Reflective OPSD update (chunked LM-head backward -> ~250 MiB peak logits!)
            if hasattr(model, "gradient_checkpointing_enable"):
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            model.train()
            if hasattr(model, "config"):
                model.config.use_cache = False
            opt.zero_grad(set_to_none=True)
            tot_loss, tot_kl, tot_adv = 0.0, 0.0, 0.0
            n_r = len(rollouts)
            for i, r_ids in enumerate(rollouts):
                old_lp_b = old_lps[i].unsqueeze(0)
                t_lp_b = teacher_lps[i].unsqueeze(0)
                resp_m = torch.ones_like(old_lp_b)
                act_m = build_reflective_opsd_mask(
                    old_lp_b,
                    t_lp_b,
                    resp_m,
                    answer_start_indices=[ans_starts[i]],
                    think_keep_quantile=args.think_keep_quantile,
                )
                m_i = chunked_opsd_loss_and_backward(
                    model,
                    s_p_ids,
                    r_ids,
                    old_lps[i],
                    teacher_lps[i],
                    act_m[0],
                    verifier_weight=ver_weights[i],
                    loss_scale=1.0 / n_r,
                    chunk_size=256,
                    amp_dtype=amp_dtype,
                    scaler=scaler,
                )
                tot_loss += m_i["loss"] / n_r
                tot_kl += m_i["rev_kl"] / n_r
                tot_adv += m_i["mean_abs_adv"] / n_r

            if not math.isfinite(tot_loss) or not math.isfinite(tot_kl):
                raise RuntimeError(f"Non-finite OPSD metrics at step {step}: loss={tot_loss!r} rev_kl={tot_kl!r}")
            scaler.unscale_(opt)
            gnorm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
            nan_streak = check_finite_grad_norm(gnorm, nan_streak, step=step, stage="opsd", max_streak=2)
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
                    f"[warn] Skipping OPSD optimizer step {step} due to non-finite gnorm={gnorm!r} "
                    f"(streak={nan_streak}/2).",
                    flush=True,
                )
            steps_done += 1

            rec = {
                "step": step,
                "loss": round(tot_loss, 5),
                "rev_kl": round(tot_kl, 4),
                "mean_abs_adv": round(tot_adv, 4),
                "grad_norm": round(gnorm, 4) if grad_applied else None,
                "grad_applied": grad_applied,
                "mean_toks": round(sum(len(r) for r in rollouts) / n_r, 1),
                "stub_clean_pct": round(100.0 * stub_clean_count / n_r, 1),
                "think_ok_pct": round(100.0 * think_ok_count / n_r, 1),
                "elapsed_sec": round(time.perf_counter() - t0, 1),
            }
            mf.write(json.dumps(rec) + "\n")
            mf.flush()
            gnorm_str = f"{gnorm:.3f}" if grad_applied else str(gnorm)
            print(
                f"[opsd {step:03d}/{args.steps:03d}] loss={rec['loss']:.4f} rev_kl={rec['rev_kl']:.3f} "
                f"think={rec['think_ok_pct']:5.1f}% stub_ok={rec['stub_clean_pct']:5.1f}% "
                f"toks={rec['mean_toks']:5.1f} gnorm={gnorm_str} applied={grad_applied} t={rec['elapsed_sec']:.0f}s",
                flush=True,
            )

            if step % args.save_every == 0 or step == args.steps:
                ckpt = out_dir / f"adapter_step_{step:03d}"
                model.save_pretrained(ckpt)
                tok.save_pretrained(ckpt)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    final_dir = out_dir / "adapter_final"
    model.save_pretrained(final_dir)
    tok.save_pretrained(final_dir)
    elapsed_total = round(time.perf_counter() - t0, 1)
    peak_mb = round(torch.cuda.max_memory_allocated() / 1e6, 1) if torch.cuda.is_available() else 0.0
    summary = {
        "steps_done": steps_done,
        "finite_grad_steps": finite_grad_steps,
        "skipped_grad_steps": skipped_grad_steps,
        "last_gnorm": round(last_gnorm, 4) if last_gnorm is not None else None,
        "target_steps": args.steps,
        "elapsed_sec": elapsed_total,
        "sec_per_step": round(elapsed_total / max(steps_done, 1), 2),
        "peak_vram_mb": peak_mb,
        "amp_dtype": str(amp_dtype),
        "grad_scaler": scaler.is_enabled(),
        "native_bf16": use_bf16,
        "stopped_by_wall_cap": stopped_by_wall_cap,
    }
    (out_dir / "opsd_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[done] Saved Motif-4B Stage 2 OPSD adapter -> {final_dir} | {json.dumps(summary)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
