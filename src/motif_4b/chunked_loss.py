"""Memory-efficient Chunked LM-Head Cross-Entropy & OPSD Backward for Large-Vocab Models (248K Qwen3.5).

Why this exists:
  `Qwen/Qwen3.5-4B` has `vocab_size = 248,320`. Materializing full FP32 logits for a 3,072-token
  sequence inside standard `model(input_ids, labels=...)` allocates `3072 x 248320 x 4B = 3.05 GiB`
  per copy (~9 GiB across logits + shifted logits + backward grad_logits), causing OOM on 15 GB T4 GPUs.

Solution (mathematically identical to full-logits loss):
  1. Run the transformer backbone (`last_hidden_state`, shape `[1, L, H]`, only ~15 MiB) without calling `lm_head`.
  2. Filter to ONLY active response/assistant token positions (`labels != -100`).
  3. Detach `h_leaf = h_act.detach().requires_grad_(True)` and loop over chunks of `chunk_size=256` tokens
     through `lm_head`, calling `backward()` on each chunk (~250 MiB peak instead of ~9 GiB — a 36x reduction!).
  4. Propagate `h_act.backward(h_leaf.grad)` once through the backbone.
"""

from __future__ import annotations

from typing import Any


def get_backbone_and_lm_head(model: Any) -> tuple[Any, Any]:
    """Return `(text_backbone, lm_head)` from a CausalLM, ConditionalGeneration, or PEFT-wrapped model."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    lm_head = base.get_output_embeddings()
    if lm_head is None:
        raise RuntimeError(f"Model {type(base).__name__} has no output embeddings (lm_head).")
    if hasattr(base, "model") and hasattr(base.model, "language_model"):
        backbone = base.model.language_model
    elif hasattr(base, "model"):
        backbone = base.model
    elif hasattr(base, "transformer"):
        backbone = base.transformer
    else:
        raise RuntimeError(f"Cannot locate text backbone on {type(base).__name__}.")
    return backbone, lm_head


def chunked_sft_loss_and_backward(
    model: Any,
    input_ids: Any,
    labels: Any,
    *,
    attention_mask: Any | None = None,
    grad_accum: int = 1,
    chunk_size: int = 256,
    amp_dtype: Any = None,
    scaler: Any | None = None,
) -> float:
    """Exact chunked causal-LM cross-entropy forward + backward with ~250 MiB LM-head peak VRAM.

    Returns the unscaled microbatch loss contribution (`loss / grad_accum`).
    """
    import torch
    import torch.nn.functional as F

    backbone, lm_head = get_backbone_and_lm_head(model)
    dev = input_ids.device
    use_amp = dev.type == "cuda" and amp_dtype is not None

    bk_kwargs: dict[str, Any] = {"input_ids": input_ids, "use_cache": False}
    if attention_mask is not None:
        bk_kwargs["attention_mask"] = attention_mask

    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
        out = backbone(**bk_kwargs)
        hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]

    # Causal shift: position t predicts label t+1
    shift_h = hidden[:, :-1, :].reshape(-1, hidden.shape[-1])
    shift_y = labels[:, 1:].reshape(-1)
    active_mask = shift_y != -100
    n_active = int(active_mask.sum().item())
    if n_active == 0:
        return 0.0

    h_act = shift_h[active_mask]
    y_act = shift_y[active_mask]

    h_leaf = h_act.detach().requires_grad_(True)
    denom = float(n_active * max(1, int(grad_accum)))
    total_loss_val = 0.0

    for start in range(0, n_active, chunk_size):
        end = min(start + chunk_size, n_active)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            logits_c = lm_head(h_leaf[start:end])
        loss_c = F.cross_entropy(logits_c.float(), y_act[start:end], reduction="sum") / denom
        total_loss_val += float(loss_c.detach().item())
        if scaler is not None:
            scaler.scale(loss_c).backward()
        else:
            loss_c.backward()
        del logits_c, loss_c

    assert h_leaf.grad is not None
    h_act.backward(h_leaf.grad)
    del hidden, shift_h, h_act, h_leaf
    return total_loss_val


def chunked_token_logprobs_no_grad(
    model: Any,
    prompt_ids: list[int],
    resp_ids: list[int],
    *,
    chunk_size: int = 256,
    amp_dtype: Any = None,
) -> Any:
    """Compute exact per-token log-probs of `resp_ids` given `prompt_ids` under `no_grad` in chunks."""
    import torch

    backbone, lm_head = get_backbone_and_lm_head(model)
    dev = next(model.parameters()).device
    use_amp = dev.type == "cuda" and amp_dtype is not None
    p_len = len(prompt_ids)
    r_len = len(resp_ids)
    full = torch.tensor([prompt_ids + resp_ids], dtype=torch.long, device=dev)

    with torch.no_grad():
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            out = backbone(input_ids=full, use_cache=False)
            hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
        h_resp = hidden[0, p_len - 1 : p_len - 1 + r_len, :]
        targets = full[0, p_len : p_len + r_len]

        chunks: list[Any] = []
        for start in range(0, r_len, chunk_size):
            end = min(start + chunk_size, r_len)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                logits_c = lm_head(h_resp[start:end])
            lp_c = torch.log_softmax(logits_c.float(), dim=-1).gather(
                1, targets[start:end].unsqueeze(1)
            ).squeeze(1)
            chunks.append(lp_c)
            del logits_c
        return torch.cat(chunks, dim=0)


def chunked_opsd_loss_and_backward(
    model: Any,
    prompt_ids: list[int],
    resp_ids: list[int],
    old_logp: Any,
    teacher_logp: Any,
    active_mask: Any,
    *,
    verifier_weight: float = 1.0,
    loss_scale: float = 1.0,
    clip_adv: float = 10.0,
    ppo_clip_low: float = 0.20,
    ppo_clip_high: float = 0.28,
    chunk_size: int = 256,
    amp_dtype: Any = None,
    scaler: Any | None = None,
) -> dict[str, float]:
    """Exact chunked OPSD reverse-KL surrogate forward + backward with ~250 MiB LM-head peak VRAM."""
    import torch

    backbone, lm_head = get_backbone_and_lm_head(model)
    dev = next(model.parameters()).device
    use_amp = dev.type == "cuda" and amp_dtype is not None
    p_len = len(prompt_ids)
    r_len = len(resp_ids)
    full = torch.tensor([prompt_ids + resp_ids], dtype=torch.long, device=dev)

    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
        out = backbone(input_ids=full, use_cache=False)
        hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]

    h_resp = hidden[0, p_len - 1 : p_len - 1 + r_len, :]
    targets = full[0, p_len : p_len + r_len]

    old_1d = old_logp.reshape(-1).to(dev)
    t_1d = teacher_logp.reshape(-1).to(dev)
    m_1d = active_mask.reshape(-1).float().to(dev)
    denom = m_1d.sum().clamp_min(1.0)

    with torch.no_grad():
        adv_1d = torch.clamp(t_1d - old_1d, -float(clip_adv), float(clip_adv)) * float(verifier_weight)
        mean_rev_kl = float((((old_1d - t_1d) * m_1d).sum() / denom).item())
        mean_abs_adv = float(((adv_1d.abs() * m_1d).sum() / denom).item())

    h_leaf = h_resp.detach().requires_grad_(True)
    tot_loss = 0.0
    tot_approx_kl = 0.0

    for start in range(0, r_len, chunk_size):
        end = min(start + chunk_size, r_len)
        m_c = m_1d[start:end]
        if float(m_c.sum().item()) == 0.0:
            continue
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            logits_c = lm_head(h_leaf[start:end])
        new_lp_c = torch.log_softmax(logits_c.float(), dim=-1).gather(
            1, targets[start:end].unsqueeze(1)
        ).squeeze(1)

        log_ratio = torch.clamp(new_lp_c - old_1d[start:end], -20.0, 20.0)
        ratio = torch.exp(log_ratio)
        clipped_ratio = torch.clamp(ratio, 1.0 - float(ppo_clip_low), 1.0 + float(ppo_clip_high))
        adv_c = adv_1d[start:end]
        tok_loss = -torch.minimum(ratio * adv_c, clipped_ratio * adv_c)

        loss_c = (tok_loss * m_c).sum() / denom
        tot_loss += float(loss_c.detach().item())
        tot_approx_kl += float((0.5 * (new_lp_c.detach() - old_1d[start:end]).pow(2) * m_c).sum().item()) / float(denom.item())

        scaled_c = loss_c * float(loss_scale)
        if scaler is not None:
            scaler.scale(scaled_c).backward()
        else:
            scaled_c.backward()
        del logits_c, new_lp_c, loss_c, scaled_c

    if h_leaf.grad is not None:
        h_resp.backward(h_leaf.grad)
    del hidden, h_resp, h_leaf

    return {
        "loss": tot_loss,
        "rev_kl": mean_rev_kl,
        "mean_abs_adv": mean_abs_adv,
        "approx_kl": tot_approx_kl,
        "active_tokens": float(denom.item()),
    }
