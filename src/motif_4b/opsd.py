"""On-Policy Self-Distillation (OPSD) with 2026 Reflective Uncertainty Masking (ROSD).

Core idea (Self-Distilled Reasoner, UCLA/HKU/Meta 2026; Nanbeige4.3-3B OPD):
- Student policy `pi_student(y | x)` generates `<think>...</think>` + final answer on-policy from prompt `x`.
- Privileged Teacher policy `pi_teacher(y | x, h)` — using the **exact same 4B weights** (zero extra 70B VRAM!) —
  conditions on prompt `x` PLUS privileged reference solution / reasoning trace `h`.
- Minimizes dense token-level reverse-KL divergence on the student's own tokens `y`:
    adv_t = clip(log pi_teacher(y_t | x, h, y_<t) - log pi_student_old(y_t | x, y_<t), -clip_val, +clip_val)
    L_opsd = -mean_{active t} [ w_ver * sg(adv_t) * log pi_student(y_t | x, y_<t) ]

2026 Thinking-Model Fix (ROSD / Reflective Masking):
- Inside `<think>...</think>`, blind per-token alignment can suppress healthy self-correction/backtracking.
- We preserve full supervision on all answer tokens (after `</think>`) and apply selective top-divergence /
  entropy masking inside `<think>`, while down-weighting (`pass_scale=0.25`) trajectories that already pass
  deterministic verification cleanly so valid alternative reasoning paths are never crushed.
"""

from __future__ import annotations

from typing import Any

PRIVILEGED_TEACHER_PREFIX = (
    "You are acting as a privileged reasoning teacher guiding a student solution. "
    "Use the verified reference solution below as ground-truth context to judge and guide every step cleanly, "
    "without ever mentioning that you saw a reference.\n\n"
    "=== VERIFIED REFERENCE SOLUTION ===\n"
    "{reference}\n"
    "=== END REFERENCE ===\n\n"
)


def build_privileged_teacher_messages(
    student_messages: list[dict[str, str]],
    reference_solution: str,
) -> list[dict[str, str]]:
    """Construct privileged teacher chat messages by injecting verified trace `h` into system context."""
    ref_block = PRIVILEGED_TEACHER_PREFIX.format(reference=reference_solution.strip())
    out = [dict(m) for m in student_messages]
    if out and out[0]["role"] == "system":
        out[0]["content"] = ref_block + out[0]["content"]
    else:
        out.insert(0, {"role": "system", "content": ref_block.strip()})
    return out


def build_reflective_opsd_mask(
    logp_student_old: Any,
    logp_teacher: Any,
    resp_mask: Any,
    *,
    answer_start_indices: list[int] | None = None,
    think_keep_quantile: float = 0.50,
    min_abs_diff: float = 0.15,
) -> Any:
    """Build ROSD token mask: keep 100% of final-answer tokens + high-divergence tokens inside `<think>`.

    Preserves natural exploratory phrasing inside `<think>` while applying dense supervision wherever
    the student materially diverges from the privileged teacher or emits the final answer.
    """
    import torch

    bsz, seq_len = resp_mask.shape
    abs_diff = (logp_teacher - logp_student_old).abs()
    mask = torch.zeros_like(resp_mask, dtype=torch.float32)

    for b in range(bsz):
        valid = resp_mask[b] > 0.5
        n_valid = int(valid.sum().item())
        if n_valid == 0:
            continue
        ans_start = answer_start_indices[b] if answer_start_indices is not None else 0
        ans_start = max(0, min(int(ans_start), seq_len))

        # 1) Keep 100% of final-answer tokens (after </think>)
        if ans_start < seq_len:
            mask[b, ans_start:] = resp_mask[b, ans_start:].float()

        # 2) Inside <think> (0 .. ans_start), focus on top-divergence correction points
        if ans_start > 0:
            think_valid = valid[:ans_start]
            if int(think_valid.sum().item()) > 0:
                think_diffs = abs_diff[b, :ans_start][think_valid]
                q = min(max(float(think_keep_quantile), 0.0), 0.99)
                thresh = max(float(torch.quantile(think_diffs.float(), q).item()), float(min_abs_diff))
                sel = think_valid & (abs_diff[b, :ans_start] >= thresh)
                if int(sel.sum().item()) == 0:
                    # Fallback: supervise at least the highest-divergence thought tokens
                    top_idx = torch.argmax(abs_diff[b, :ans_start] * think_valid.float())
                    mask[b, top_idx] = 1.0
                else:
                    mask[b, :ans_start] = sel.float()

        if float(mask[b].sum().item()) < 1.0:
            mask[b] = resp_mask[b].float()
    return mask


def compute_opsd_loss(
    student_logp: Any,
    student_old_logp: Any,
    teacher_logp: Any,
    active_mask: Any,
    *,
    verifier_weights: Any | None = None,
    clip_adv: float = 10.0,
    ppo_clip_low: float = 0.20,
    ppo_clip_high: float = 0.28,
) -> tuple[Any, dict[str, float]]:
    """Compute clipped On-Policy Self-Distillation reverse-KL surrogate loss.

    Combines dense token-level teacher-student log-ratio advantages (clamped to `[-clip_adv, +clip_adv]`)
    with DAPO Clip-Higher importance ratios (`[1 - 0.20, 1 + 0.28]`) so multi-step updates stay rock-solid.
    """
    import torch

    with torch.no_grad():
        raw_adv = teacher_logp - student_old_logp
        adv = torch.clamp(raw_adv, -float(clip_adv), float(clip_adv))
        if verifier_weights is not None:
            vw = verifier_weights
            if vw.ndim == 1:
                vw = vw.unsqueeze(-1)
            adv = adv * vw

    log_ratio = torch.clamp(student_logp - student_old_logp, -20.0, 20.0)
    ratio = torch.exp(log_ratio)
    clipped_ratio = torch.clamp(ratio, 1.0 - float(ppo_clip_low), 1.0 + float(ppo_clip_high))

    surr1 = ratio * adv
    surr2 = clipped_ratio * adv
    tok_loss = -torch.minimum(surr1, surr2)

    m = active_mask.float()
    denom = m.sum().clamp_min(1.0)
    loss = (tok_loss * m).sum() / denom

    with torch.no_grad():
        mean_rev_kl = ((student_old_logp - teacher_logp) * m).sum() / denom
        mean_abs_adv = (adv.abs() * m).sum() / denom
        approx_kl = (0.5 * (student_logp - student_old_logp).pow(2) * m).sum() / denom

    metrics = {
        "loss": float(loss.detach().item()),
        "rev_kl": float(mean_rev_kl.item()),
        "mean_abs_adv": float(mean_abs_adv.item()),
        "approx_kl": float(approx_kl.item()),
        "active_tokens": float(denom.item()),
    }
    return loss, metrics
