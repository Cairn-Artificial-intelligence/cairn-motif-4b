"""Streaming 75/25 Frontier-Teacher `<think>` Dataset Builder for Cairn Motif-4B (`Qwen/Qwen3.5-4B`).

Implements the exact CAIRN-TR-2026-03B Post-Mortem data architecture:
- 75% Frontier-Teacher `<think>` Reasoning & Code (`open-r1/Mixture-of-Thoughts [code]` +
  `HuggingFaceTB/smoltalk2 [SFT/OpenThoughts3_1.2M_think]`).
- 25% Anti-Amnesia Blend (`HuggingFaceTB/smoltalk2 [SFT/multi_turn_reasoning_if_think]` +
  `HuggingFaceTB/smoltalk2 [SFT/aya_dataset_Qwen3_32B_think]` + `Vikhrmodels/GrandMaster-PRO-MAX [ru]` +
  curated Cairn Identity & Zero-Stub Multi-Turn Web/Rust Pack).
- Strict zero-truncation token budget (never slices inside `<think>...</think>`) + anti-stub filter + dedup.
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

from .anti_stub import validate_training_conversation
from .identity_pack import build_cairn_identity_and_craft_pack


@dataclass(frozen=True)
class SourceSpec:
    name: str
    dataset_id: str
    config: str | None
    split: str
    weight: float
    require_think: bool = True
    lang_filter: str | None = None
    messages_key: str = "messages"
    require_correct_col: str | None = None


DEFAULT_SOURCES: tuple[SourceSpec, ...] = (
    # --- 75% Frontier-Teacher <think> Code & Reasoning (all verified <=4K-tok rich!) ---
    SourceSpec(
        name="kodcode_r1_verified_think",
        dataset_id="KodCode/KodCode-V1-SFT-R1",
        config=None,
        split="train",
        weight=0.44,
        require_think=True,
        messages_key="conversations",
        require_correct_col="r1_correctness",
    ),
    SourceSpec(
        name="nemotron_r1_think",
        dataset_id="HuggingFaceTB/smoltalk2",
        config="Mid",
        split="Llama_Nemotron_Post_Training_Dataset_reasoning_r1",
        weight=0.29,
        require_think=True,
        messages_key="messages",
    ),
    # --- 25% Anti-Amnesia Multi-Turn + Multilingual/RU + Cairn Identity ---
    SourceSpec(
        name="smoltalk2_multiturn_if_think",
        dataset_id="HuggingFaceTB/smoltalk2",
        config="SFT",
        split="multi_turn_reasoning_if_think",
        weight=0.10,
        require_think=True,
        messages_key="messages",
    ),
    SourceSpec(
        name="smoltalk2_multilingual8_think",
        dataset_id="HuggingFaceTB/smoltalk2",
        config="SFT",
        split="smoltalk_multilingual8_Qwen3_32B_think",
        weight=0.07,
        require_think=True,
        messages_key="messages",
    ),
    SourceSpec(
        name="grandmaster_ru_multiturn",
        dataset_id="Vikhrmodels/GrandMaster-PRO-MAX",
        config=None,
        split="train",
        weight=0.05,
        require_think=False,
        lang_filter="ru",
        messages_key="conversation",
    ),
    # Remaining ~0.05 reserved for Cairn Identity + Anti-Stub Interactive Craft Pack
)


def _prompt_fingerprint(messages: list[dict[str, str]]) -> str:
    first_user = next((m["content"] for m in messages if m["role"] == "user"), "")
    norm = " ".join(first_user.lower().split())[:240]
    return hashlib.sha1(norm.encode("utf-8")).hexdigest()


def compute_source_quotas(total_examples: int, sources: tuple[SourceSpec, ...] = DEFAULT_SOURCES) -> dict[str, int]:
    """Compute exact per-source example quotas summing to `total_examples`."""
    quotas: dict[str, int] = {}
    allocated = 0
    for spec in sources:
        q = max(1, int(round(total_examples * spec.weight)))
        quotas[spec.name] = q
        allocated += q
    quotas["cairn_identity_craft"] = max(len(build_cairn_identity_and_craft_pack()), total_examples - allocated)
    return quotas


def extract_and_filter_rows(
    rows: Iterable[dict[str, Any]],
    *,
    spec: SourceSpec,
    quota: int,
    max_chars: int = 16000,
    max_tokens_hint: int = 3800,
    seen_hashes: set[str] | None = None,
    contamination_substrings: tuple[str, ...] = (),
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Filter raw streaming rows into clean, deduplicated, zero-stub `Qwen3.5-4B` conversations."""
    seen = seen_hashes if seen_hashes is not None else set()
    accepted: list[dict[str, Any]] = []
    stats: dict[str, int] = {"scanned": 0, "accepted": 0, "rejected_len": 0, "rejected_stub": 0, "rejected_other": 0}

    for row in rows:
        if len(accepted) >= quota:
            break
        stats["scanned"] += 1

        if spec.require_correct_col is not None:
            cv = row.get(spec.require_correct_col)
            if cv not in (True, "True", "true", 1):
                stats["rejected_other"] += 1
                continue

        if spec.lang_filter is not None:
            pl = str(row.get("prompt_lang") or "").lower()
            al = str(row.get("answer_lang") or "").lower()
            if pl != spec.lang_filter or al != spec.lang_filter:
                stats["rejected_other"] += 1
                continue

        num_toks = row.get("num_tokens")
        if isinstance(num_toks, (int, float)) and num_toks > max_tokens_hint:
            stats["rejected_len"] += 1
            continue

        raw_msgs = row.get(spec.messages_key)
        if not isinstance(raw_msgs, list):
            stats["rejected_other"] += 1
            continue

        ok, reason, cleaned = validate_training_conversation(
            raw_msgs,
            require_think_on_last=spec.require_think,
            min_thought_chars=32 if spec.require_think else 0,
            max_total_chars=max_chars,
            check_stubs=True,
        )
        if not ok:
            if "too_long" in reason:
                stats["rejected_len"] += 1
            elif "stub" in reason or "leak" in reason:
                stats["rejected_stub"] += 1
            else:
                stats["rejected_other"] += 1
            continue

        # Anti-contamination check against blind eval suites
        if contamination_substrings:
            joined = " ".join(m["content"] for m in cleaned if m["role"] == "user").lower()
            if any(sub in joined for sub in contamination_substrings):
                stats["rejected_other"] += 1
                continue

        fp = _prompt_fingerprint(cleaned)
        if fp in seen:
            stats["rejected_other"] += 1
            continue
        seen.add(fp)

        accepted.append(
            {
                "source": spec.name,
                "dataset_id": spec.dataset_id,
                "has_think": spec.require_think,
                "messages": cleaned,
            }
        )
        stats["accepted"] += 1

    return accepted, stats


def build_blended_dataset_streaming(
    *,
    total_examples: int = 12000,
    val_examples: int = 200,
    out_dir: str | Path,
    max_chars: int = 16000,
    max_tokens_hint: int = 3800,
    seed: int = 1337,
    sources: tuple[SourceSpec, ...] = DEFAULT_SOURCES,
    contamination_substrings: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Stream all sources from Hugging Face Hub, blend 75/25, and write train/val JSONL + manifest."""
    from datasets import load_dataset

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    quotas = compute_source_quotas(total_examples + val_examples, sources=sources)
    seen: set[str] = set()
    all_records: list[dict[str, Any]] = []
    source_stats: dict[str, Any] = {}

    for spec in sources:
        q = quotas[spec.name]
        print(f"[dataset] Streaming {spec.dataset_id} ({spec.config}/{spec.split}) quota={q}...", flush=True)
        load_kwargs: dict[str, Any] = {"split": spec.split, "streaming": True}
        if spec.config is not None:
            ds = load_dataset(spec.dataset_id, spec.config, **load_kwargs)
        else:
            ds = load_dataset(spec.dataset_id, **load_kwargs)
        rows, st = extract_and_filter_rows(
            ds,
            spec=spec,
            quota=q,
            max_chars=max_chars,
            max_tokens_hint=max_tokens_hint,
            seen_hashes=seen,
            contamination_substrings=contamination_substrings,
        )
        all_records.extend(rows)
        source_stats[spec.name] = {**asdict(spec), **st}
        print(f"  -> accepted {st['accepted']}/{q} (scanned={st['scanned']}, stub_rej={st['rejected_stub']})", flush=True)

    # Add curated Cairn Identity & Zero-Stub Multi-Turn Craft Pack (gently repeated to match quota)
    craft_base = build_cairn_identity_and_craft_pack()
    valid_craft: list[dict[str, Any]] = []
    for item in craft_base:
        ok, reason, cleaned = validate_training_conversation(
            item["messages"],
            require_think_on_last=True,
            min_thought_chars=24,
            max_total_chars=max(max_chars, 24000),
            check_stubs=True,
        )
        assert ok, f"Curated Cairn craft pack item failed validation: {reason}"
        valid_craft.append(
            {
                "source": "cairn_identity_craft",
                "dataset_id": "cairn_curated",
                "has_think": True,
                "messages": cleaned,
            }
        )

    craft_quota = quotas["cairn_identity_craft"]
    craft_rows = [valid_craft[i % len(valid_craft)] for i in range(craft_quota)]
    all_records.extend(craft_rows)
    source_stats["cairn_identity_craft"] = {"unique": len(valid_craft), "accepted": len(craft_rows)}

    rng = random.Random(seed)
    rng.shuffle(all_records)

    # Hold out validation split (excluding repeated identity items so val is clean)
    non_craft = [r for r in all_records if r["source"] != "cairn_identity_craft"]
    val_set = non_craft[: min(val_examples, len(non_craft) // 10 or val_examples)]
    val_ids = {id(r) for r in val_set}
    train_set = [r for r in all_records if id(r) not in val_ids]

    train_path = out / "motif_4b_train.jsonl"
    val_path = out / "motif_4b_val.jsonl"
    with train_path.open("w", encoding="utf-8") as f:
        for rec in train_set:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    with val_path.open("w", encoding="utf-8") as f:
        for rec in val_set:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    manifest = {
        "total_train": len(train_set),
        "total_val": len(val_set),
        "max_chars": max_chars,
        "max_tokens_hint": max_tokens_hint,
        "seed": seed,
        "think_share_pct": round(100.0 * sum(1 for r in train_set if r["has_think"]) / max(len(train_set), 1), 2),
        "sources": source_stats,
        "train_path": str(train_path),
        "val_path": str(val_path),
    }
    (out / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest
