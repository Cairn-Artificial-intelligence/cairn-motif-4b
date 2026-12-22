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
    assert quotas["kodcode_r1_verified_think"] == 4500
    assert quotas["nemotron_r1_think"] == 3000
    assert quotas["cairn_identity_craft"] >= 200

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
