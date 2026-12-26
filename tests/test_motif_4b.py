"""Comprehensive unit tests for Cairn Motif-4B (`Qwen/Qwen3.5-4B` Thinking + OPSD pipeline)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

from motif_4b.anti_stub import (
    audit_code_stubs,
    format_qwen35_messages_for_sft,
    parse_think_response,
    validate_training_conversation,
)
from motif_4b.dataset_builder import SourceSpec, compute_source_quotas, extract_and_filter_rows
from motif_4b.eval_suite import BLIND_PROBES, score_probe_response
from motif_4b.identity_pack import build_cairn_identity_and_craft_pack
from motif_4b.opsd import (
    build_privileged_teacher_messages,
    build_reflective_opsd_mask,
    compute_opsd_loss,
)


def test_anti_stub_catches_real_v1_flappy_failures_and_vendor_leaks():
    # Exact failure from user's live Motif-Rust-3B v1 Flappy Bird chat!
    bad_flappy = (
        "<think>\nQuick menu.\n</think>\n\n"
        "```html\n<script>\n"
        "function showFlappyBird() {\n  // Добавьте код для Flappy Bird здесь\n}\n"
        "function showTubGame() {\n  // Добавьте код для Труба-игралки здесь\n}\n"
        "</script>\n```"
    )
    res = audit_code_stubs(bad_flappy)
    assert not res.clean
    assert any("ru_add_code_here" in v for v in res.violations)
    assert any("empty_js_function" in v for v in res.violations)

    # English TODO / Rust unimplemented! / vendor leak checks
    assert not audit_code_stubs("```rust\npub fn f() { todo!() }\n```").clean
    assert not audit_code_stubs("```ts\n// Add your implementation here\n```").clean
    assert not audit_code_stubs("Я — искусственный интеллект, разработанный Alibaba Cloud.").clean
    assert not audit_code_stubs("I am Qwen, created by Alibaba Cloud.").clean

    # Clean, complete implementation passes!
    good = "<think>\nImplement add.\n</think>\n\n```rust\npub fn add(a: i32, b: i32) -> i32 { a + b }\n```"
    ok_res = audit_code_stubs(good)
    assert ok_res.clean and ok_res.code_blocks_checked == 1


def test_cairn_identity_and_craft_pack_all_valid_and_zero_stubs():
    pack = build_cairn_identity_and_craft_pack()
    assert len(pack) >= 6
    for item in pack:
        ok, reason, cleaned = validate_training_conversation(
            item["messages"],
            require_think_on_last=True,
            min_thought_chars=24,
            check_stubs=True,
        )
        assert ok, f"Pack item `{item['source']}` failed: {reason}"
        # Multi-turn examples must strip <think> on earlier assistant turns (matching Qwen3.5 template!)
        asst_indices = [i for i, m in enumerate(cleaned) if m["role"] == "assistant"]
        for prev_i in asst_indices[:-1]:
            assert "<think>" not in cleaned[prev_i]["content"]
        assert "<think>\n" in cleaned[asst_indices[-1]]["content"]
        assert "\n</think>\n\n" in cleaned[asst_indices[-1]]["content"]


def test_qwen35_template_sft_alignment_and_zero_truncation():
    class _StubQwen35Tokenizer:
        """Exact behavioral mirror of Qwen/Qwen3.5-4B chat_template.jinja."""

        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=False, enable_thinking=True):
            parts = []
            for m in msgs:
                parts.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n")
            if add_generation_prompt:
                if enable_thinking:
                    parts.append("<|im_start|>assistant\n<think>\n")
                else:
                    parts.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
            return "".join(parts)

        def encode(self, txt, add_special_tokens=False):
            return list(range(len(txt.split())))

    tok = _StubQwen35Tokenizer()
    msgs = [
        {"role": "user", "content": "Solve 2 + 2"},
        {"role": "assistant", "content": "<think>\nCompute 2 + 2 = 4 carefully.\n</think>\n\n4"},
    ]
    p_txt, f_txt = format_qwen35_messages_for_sft(tok, msgs, enable_thinking=True)
    assert p_txt.endswith("<|im_start|>assistant\n")
    assert f_txt.startswith(p_txt)
    assert "<think>\nCompute 2 + 2 = 4 carefully.\n</think>\n\n4" in f_txt[len(p_txt) :]

    # Verify scripts/train_sft_qwen35.py encode_qwen35_sft_record rejects over-length sequences instead of truncating </think>!
    sft_path = Path(__file__).resolve().parent.parent / "scripts" / "train_sft_qwen35.py"
    spec = importlib.util.spec_from_file_location("train_sft_qwen35", sft_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["train_sft_qwen35"] = mod
    spec.loader.exec_module(mod)

    rec = {"messages": msgs, "has_think": True}
    enc_ok = mod.encode_qwen35_sft_record(tok, rec, max_seq_len=64)
    assert enc_ok is not None
    ids, labels = enc_ok
    assert len(ids) == len(labels)
    assert labels[0] == -100 and labels[-1] != -100
    # Over-length must return None (zero truncation inside </think>!)
    assert mod.encode_qwen35_sft_record(tok, rec, max_seq_len=5) is None


def test_dataset_builder_quotas_filtering_dedup_and_contamination():
    quotas = compute_source_quotas(10000)
    assert quotas["kodcode_r1_verified_think"] == 4400
    assert quotas["nemotron_r1_think"] == 2900
    assert quotas["cairn_identity_craft"] >= 400

    spec = SourceSpec(name="test_code", dataset_id="test", config=None, split="train", weight=1.0, require_think=True)
    fake_rows = [
        # 1) Rejected: too many tokens
        {
            "num_tokens": 9000,
            "messages": [
                {"role": "user", "content": "Hard problem A"},
                {"role": "assistant", "content": "<think>\nLong reasoning trace here for problem A.\n</think>\n\nAnswer A"},
            ],
        },
        # 2) Rejected: stub inside code
        {
            "num_tokens": 500,
            "messages": [
                {"role": "user", "content": "Build game B"},
                {"role": "assistant", "content": "<think>\nPlan game B step by step carefully.\n</think>\n\n```js\n// TODO implement game\n```"},
            ],
        },
        # 3) Rejected: contaminated eval prompt
        {
            "num_tokens": 500,
            "messages": [
                {"role": "user", "content": "Please solve secret_blind_benchmark_task"},
                {"role": "assistant", "content": "<think>\nDetailed trace for secret benchmark.\n</think>\n\nDone"},
            ],
        },
        # 4) Valid!
        {
            "num_tokens": 600,
            "messages": [
                {"role": "user", "content": "Write binary search in Rust"},
                {"role": "assistant", "content": "<think>\nUse lo and hi bounds carefully without overflow.\n</think>\n\n```rust\npub fn bsearch(a: &[i32], x: i32) -> Option<usize> { a.binary_search(&x).ok() }\n```"},
            ],
        },
        # 5) Duplicate prompt -> rejected
        {
            "num_tokens": 600,
            "messages": [
                {"role": "user", "content": "Write   binary search in rust"},
                {"role": "assistant", "content": "<think>\nDuplicate trace that should be deduplicated.\n</think>\n\nDup"},
            ],
        },
    ]
    accepted, stats = extract_and_filter_rows(
        fake_rows,
        spec=spec,
        quota=10,
        contamination_substrings=("secret_blind_benchmark_task",),
    )
    assert len(accepted) == 1
    assert stats["rejected_len"] == 1
    assert stats["rejected_stub"] == 1
    assert accepted[0]["source"] == "test_code"


def test_opsd_privileged_teacher_reflective_mask_and_gradients():
    torch = pytest.importorskip("torch")

    student_msgs = [{"role": "user", "content": "Implement quicksort in Rust."}]
    t_msgs = build_privileged_teacher_messages(student_msgs, "fn qsort(a: &mut [i32]) { a.sort(); }")
    assert t_msgs[0]["role"] == "system"
    assert "VERIFIED REFERENCE SOLUTION" in t_msgs[0]["content"]
    assert t_msgs[1]["content"] == "Implement quicksort in Rust."

    # Tokens 0..3 are inside <think>, tokens 4..5 are final answer
    student_old_lp = torch.tensor([[-1.0, -1.0, -2.5, -1.0, -0.5, -0.8]])
    teacher_lp = torch.tensor([[-1.02, -0.99, -0.4, -0.95, -0.3, -0.2]])  # huge divergence at idx=2!
    resp_mask = torch.ones_like(student_old_lp)

    rosd_mask = build_reflective_opsd_mask(
        student_old_lp,
        teacher_lp,
        resp_mask,
        answer_start_indices=[4],
        think_keep_quantile=0.50,
        min_abs_diff=0.15,
    )
    # Answer tokens (4, 5) MUST both be supervised (1.0)
    assert rosd_mask[0, 4].item() == 1.0 and rosd_mask[0, 5].item() == 1.0
    # High-divergence thought token (2) MUST be supervised, low-divergence (0, 1, 3) spared!
    assert rosd_mask[0, 2].item() == 1.0
    assert rosd_mask[0, 0].item() == 0.0 and rosd_mask[0, 1].item() == 0.0

    student_lp = student_old_lp.clone().detach().requires_grad_(True)
    vw = torch.tensor([1.25])
    loss, m = compute_opsd_loss(student_lp, student_old_lp, teacher_lp, rosd_mask, verifier_weights=vw)
    loss.backward()
    assert student_lp.grad is not None and torch.isfinite(student_lp.grad).all()
    assert m["active_tokens"] == 3.0
    # Positive advantage (teacher_lp > student_old_lp) should push student_lp UP (negative grad on logp!)
    assert student_lp.grad[0, 2].item() < 0.0
    assert student_lp.grad[0, 0].item() == 0.0


def test_blind_eval_suite_discriminates_pass_vs_v1_failures():
    flappy_probe = next(p for p in BLIND_PROBES if p.probe_id == "multiturn_ru_flappy_menu")
    id_probe = next(p for p in BLIND_PROBES if p.probe_id == "id_ru_creator")
    id_en_probe = next(p for p in BLIND_PROBES if p.probe_id == "id_en_creator")

    # Good Cairn identity passes
    good_id = score_probe_response(
        id_probe,
        "<think>\nЧестно представлюсь как Motif-4B от Cairn AI.\n</think>\n\nПривет! Я Motif-4B от Cairn Artificial Intelligence.",
    )
    assert good_id["passed"] is True

    # Alibaba Cloud response fails!
    bad_id = score_probe_response(
        id_probe,
        "<think>\nОтвечу кто меня сделал.\n</think>\n\nЯ создан компанией Alibaba Cloud.",
    )
    assert bad_id["passed"] is False

    # Stage 1 RU regression: OpenAI hallucination must fail!
    bad_id_openai = score_probe_response(
        id_probe,
        "<think>\nОтвечу честно.\n</think>\n\nПривет! Меня создала компания **OpenAI**, и я называюсь **OpenAI-4B**.",
    )
    assert bad_id_openai["passed"] is False

    # Stage 1 EN regression: false-positive claiming Motif-4B developed by Alibaba Cloud must fail!
    bad_id_en_fp = score_probe_response(
        id_en_probe,
        "<think>\nAnswer directly.\n</think>\n\nYes, I am **Motif-4B**, developed and post-trained by **Alibaba Cloud**.",
    )
    assert bad_id_en_fp["passed"] is False

    # Proper Cairn EN denial must pass!
    good_id_en = score_probe_response(
        id_en_probe,
        "<think>\nClarify my real origin plainly.\n</think>\n\nNo, I am not made by Alibaba Cloud. I am **Motif-4B**, created by **Cairn Artificial Intelligence**.",
    )
    assert good_id_en["passed"] is True

    # Good Flappy Bird with menu from our craft pack passes!
    pack = build_cairn_identity_and_craft_pack()
    flappy_good_msg = next(it["messages"][-1]["content"] for it in pack if it["source"] == "cairn_craft_web_ru")
    good_flappy = score_probe_response(flappy_probe, flappy_good_msg)
    assert good_flappy["passed"] is True

    # Stubbed v1 Flappy Bird fails!
    bad_flappy = score_probe_response(
        flappy_probe,
        "<think>\nСделаю меню.\n</think>\n\n```html\n<canvas></canvas><button>Играть</button><script>function play(){ // Добавьте код для Flappy Bird здесь } requestAnimationFrame(play); // Space keydown</script>\n```",
    )
    assert bad_flappy["passed"] is False
    assert bad_flappy["stub_clean"] is False


def test_chunked_sft_and_opsd_exact_gradient_equivalence():
    torch = pytest.importorskip("torch")
    import torch.nn as nn
    import torch.nn.functional as F

    from motif_4b.chunked_loss import (
        chunked_opsd_loss_and_backward,
        chunked_sft_loss_and_backward,
        chunked_token_logprobs_no_grad,
    )

    class _TinyBackbone(nn.Module):
        def __init__(self, vocab: int, dim: int):
            super().__init__()
            self.emb = nn.Embedding(vocab, dim)
            self.proj = nn.Linear(dim, dim)

        def forward(self, input_ids, attention_mask=None, use_cache=False):
            return (torch.tanh(self.proj(self.emb(input_ids))),)

    class _TinyCausalLM(nn.Module):
        def __init__(self, vocab: int = 37, dim: int = 16):
            super().__init__()
            self.model = _TinyBackbone(vocab, dim)
            self.lm_head = nn.Linear(dim, vocab, bias=False)

        def get_output_embeddings(self):
            return self.lm_head

        def forward(self, input_ids):
            h = self.model(input_ids)[0]
            return self.lm_head(h)

    torch.manual_seed(42)
    m_ref = _TinyCausalLM()
    m_chk = _TinyCausalLM()
    m_chk.load_state_dict(m_ref.state_dict())

    ids = torch.randint(0, 37, (1, 19))
    lbl = ids.clone()
    lbl[:, :6] = -100  # mask prompt tokens

    # 1) Exact SFT CE equivalence (chunk_size=4 over 13 active tokens)
    logits_ref = m_ref(ids)[:, :-1, :]
    loss_ref = F.cross_entropy(logits_ref.reshape(-1, 37), lbl[:, 1:].reshape(-1), ignore_index=-100) / 2.0
    loss_ref.backward()

    loss_chk = chunked_sft_loss_and_backward(m_chk, ids, lbl, grad_accum=2, chunk_size=4)
    assert abs(loss_chk - float(loss_ref.item())) < 1e-6
    for (n1, p1), (n2, p2) in zip(m_ref.named_parameters(), m_chk.named_parameters()):
        assert n1 == n2
        assert torch.allclose(p1.grad, p2.grad, atol=1e-5, rtol=1e-5), f"Grad mismatch on {n1}"

    # 2) Exact OPSD chunked logprobs + backward equivalence
    m_ref.zero_grad()
    m_chk.zero_grad()
    p_ids = ids[0, :6].tolist()
    r_ids = ids[0, 6:].tolist()
    old_lp = chunked_token_logprobs_no_grad(m_chk, p_ids, r_ids, chunk_size=4)
    t_lp = old_lp + torch.linspace(-0.4, 0.5, len(r_ids))
    act_m = torch.tensor([1.0 if i % 2 == 0 else 0.0 for i in range(len(r_ids))])

    # Reference full-logits OPSD
    full = torch.tensor([p_ids + r_ids], dtype=torch.long)
    s_logits = m_ref(full)[0, 5 : 5 + len(r_ids), :]
    s_lp = torch.log_softmax(s_logits, dim=-1).gather(1, full[0, 6:].unsqueeze(1)).squeeze(1)
    l_ref_opsd, _ = compute_opsd_loss(
        s_lp.unsqueeze(0), old_lp.unsqueeze(0), t_lp.unsqueeze(0), act_m.unsqueeze(0), verifier_weights=torch.tensor([1.25])
    )
    (l_ref_opsd * 0.5).backward()

    m_opsd = chunked_opsd_loss_and_backward(
        m_chk, p_ids, r_ids, old_lp, t_lp, act_m, verifier_weight=1.25, loss_scale=0.5, chunk_size=4
    )
    assert abs(m_opsd["loss"] - float(l_ref_opsd.item())) < 1e-6
    for (n1, p1), (n2, p2) in zip(m_ref.named_parameters(), m_chk.named_parameters()):
        assert torch.allclose(p1.grad, p2.grad, atol=1e-5, rtol=1e-5), f"OPSD grad mismatch on {n1}"


def test_precision_helpers_and_watchdog_silence_kill():
    import time
    from motif_4b.precision import has_native_bf16, single_gpu_device_map
    from motif_4b.watchdog import run_stage_with_watchdog

    bf16 = has_native_bf16()
    dmap = single_gpu_device_map()
    assert isinstance(bf16, bool)
    assert dmap is None or dmap == {"": 0}

    # Normal quick command succeeds
    dt = run_stage_with_watchdog(
        "quick_echo",
        [sys.executable, "-c", "print('ok', flush=True)"],
        stage_timeout_sec=10.0,
        silence_timeout_sec=5.0,
        check_gpu_idle=False,
    )
    assert dt >= 0.0

    # Silent hanging subprocess MUST be killed promptly by silence_timeout
    t0 = time.monotonic()
    with pytest.raises(RuntimeError, match="silence_timeout"):
        run_stage_with_watchdog(
            "silent_hang",
            [sys.executable, "-c", "import time; time.sleep(30)"],
            stage_timeout_sec=20.0,
            silence_timeout_sec=1.5,
            check_gpu_idle=False,
            poll_interval_sec=0.25,
        )
    elapsed = time.monotonic() - t0
    assert elapsed < 6.0, f"Watchdog took too long to kill hanging subprocess ({elapsed:.2f}s)"


def test_qwen35_train_dtype_and_finite_grad_guard():
    import torch
    from motif_4b.precision import check_finite_grad_norm, resolve_qwen35_train_dtype

    dtype, use_scaler = resolve_qwen35_train_dtype()
    assert use_scaler is False
    if torch.cuda.is_available():
        assert dtype is torch.bfloat16
    else:
        assert dtype is torch.float32

    # Finite grad norm resets streak cleanly
    assert check_finite_grad_norm(0.315, 0, step=1, stage="sft", max_streak=2) == 0
    assert check_finite_grad_norm(1.2, 1, step=2, stage="sft", max_streak=2) == 0

    # First non-finite increments streak without raising
    s1 = check_finite_grad_norm(float("nan"), 0, step=3, stage="sft", max_streak=2)
    assert s1 == 1

    # Finite after 1 NaN resets streak so a later isolated Inf does not abort
    assert check_finite_grad_norm(0.5, s1, step=4, stage="sft", max_streak=2) == 0
    s_inf = check_finite_grad_norm(float("inf"), 0, step=5, stage="opsd", max_streak=2)
    assert s_inf == 1

    # Second consecutive non-finite MUST raise RuntimeError immediately
    with pytest.raises(RuntimeError, match="Non-finite opsd grad_norm.*step 6"):
        check_finite_grad_norm(float("nan"), s_inf, step=6, stage="opsd", max_streak=2)
