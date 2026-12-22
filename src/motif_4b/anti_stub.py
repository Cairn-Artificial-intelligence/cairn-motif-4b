"""Deterministic Anti-Stub, Thought-Hygiene, and Qwen3.5-4B Native Chat-Template Utilities.

Directly encodes the lessons of CAIRN-TR-2026-03B (Post-Mortem Paper):
1. Zero tolerance for lazy placeholder comments (`// TODO`, `// Add code here`,
   `// Добавьте код ... здесь`, `... rest of implementation ...`, `unimplemented!()`).
2. Strict validation of well-formed `<think>...</think>` blocks + non-empty final answer.
3. Byte-exact alignment with `Qwen/Qwen3.5-4B` native `chat_template.jinja`:
   - Prior assistant turns strip `<think>...</think>` (only final answer kept in history).
   - Final assistant turn keeps `<think>\n{thought}\n</think>\n\n{answer}`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

# Regex patterns catching lazy placeholder comments / omitted implementations in EN & RU
STUB_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("todo_comment", re.compile(r"(?i)(?://|#|/\*|<!--)\s*(?:TODO|FIXME|XXX)\b")),
    (
        "en_add_code_here",
        re.compile(
            r"(?i)(?://|#|/\*|<!--)\s*(?:add|insert|put|implement|write)\s+(?:your\s+)?(?:the\s+)?(?:code|logic|game|implementation|handler|body)\b.*\bhere\b"
        ),
    ),
    (
        "ru_add_code_here",
        re.compile(
            r"(?i)(?://|#|/\*|<!--)\s*(?:добавьте|вставьте|напишите|реализуйте)\s+(?:ваш\s+)?(?:код|логику|игру|реализацию|функцию|обработчик).{0,60}(?:здесь|сюда|тут)"
        ),
    ),
    (
        "omitted_ellipsis_comment",
        re.compile(
            r"(?i)(?://|#|/\*|<!--)\s*(?:\.{3}|…)\s*(?:rest of|existing|previous|remaining|same as before|остальной код|предыдущий код)"
        ),
    ),
    (
        "en_placeholder_comment",
        re.compile(r"(?i)(?://|#|/\*|<!--)\s*(?:placeholder|stub implementation|implement me|left as an exercise)\b"),
    ),
    (
        "ru_placeholder_comment",
        re.compile(r"(?i)(?://|#|/\*|<!--)\s*(?:заглушка|дополнительная логика|логика (?:игры|обработки) здесь)\b"),
    ),
    ("rust_unimplemented_macro", re.compile(r"\b(?:todo!|unimplemented!)\s*\(")),
    ("py_not_implemented_stub", re.compile(r"raise\s+NotImplementedError\b")),
]

# Detect empty JS/TS event/game functions that contain only a comment or whitespace
EMPTY_JS_FN_RE = re.compile(
    r"function\s+(?!noop\b)[A-Za-z_$][\w$]*\s*\([^)]*\)\s*\{\s*(?://[^\n]*\n\s*|/\*[\s\S]*?\*/\s*)*\}",
    re.MULTILINE,
)

CODE_FENCE_RE = re.compile(r"```([a-zA-Z0-9_+-]*)\n([\s\S]*?)```")

# Upstream vendor leakage patterns we reject in identity/assistant text
VENDOR_LEAK_RE = re.compile(
    r"(?i)\b(?:created by alibaba|developed by alibaba|i am qwen|я\s*[—–-]?\s*qwen|"
    r"(?:создан|разработан)(?:а|о|ы|ный|ная|ное)?\s+(?:компанией\s+)?alibaba(?:\s+cloud)?)\b"
)


@dataclass
class ThinkParseResult:
    has_think_open: bool
    has_think_close: bool
    well_formed: bool
    thought: str
    answer: str


@dataclass
class StubAuditResult:
    clean: bool
    violations: list[str] = field(default_factory=list)
    code_blocks_checked: int = 0


def parse_think_response(text: str) -> ThinkParseResult:
    """Split an assistant response into `<think>...</think>` thought and final answer.

    Also normalizes Bespoke-Stratos `<|begin_of_thought|>...<|end_of_thought|>` / `<|begin_of_solution|>` tags.
    """
    raw = text or ""
    if "<|begin_of_thought|>" in raw and "<|end_of_thought|>" in raw:
        raw = raw.replace("<|begin_of_thought|>", "<think>").replace("<|end_of_thought|>", "</think>")
        raw = raw.replace("<|begin_of_solution|>", "").replace("<|end_of_solution|>", "")
    has_open = "<think>" in raw
    has_close = "</think>" in raw
    if has_open and has_close:
        open_idx = raw.find("<think>")
        close_idx = raw.find("</think>", open_idx + len("<think>"))
        if close_idx != -1:
            thought = raw[open_idx + len("<think>") : close_idx].strip()
            answer = raw[close_idx + len("</think>") :].strip()
            return ThinkParseResult(
                has_think_open=True,
                has_think_close=True,
                well_formed=bool(answer),
                thought=thought,
                answer=answer,
            )
    if has_close and not has_open:
        # Handle responses generated after prompt already emitted `<think>\n`
        close_idx = raw.find("</think>")
        thought = raw[:close_idx].strip()
        answer = raw[close_idx + len("</think>") :].strip()
        return ThinkParseResult(
            has_think_open=False,
            has_think_close=True,
            well_formed=bool(answer),
            thought=thought,
            answer=answer,
        )
    return ThinkParseResult(
        has_think_open=has_open,
        has_think_close=has_close,
        well_formed=False,
        thought="",
        answer=raw.strip(),
    )


def audit_code_stubs(text: str, *, check_prose_for_vendor_leak: bool = True) -> StubAuditResult:
    """Inspect final assistant answer (outside `<think>`) for lazy code stubs and placeholders."""
    parsed = parse_think_response(text)
    target = parsed.answer if parsed.has_think_close else text
    violations: list[str] = []

    if check_prose_for_vendor_leak and VENDOR_LEAK_RE.search(target):
        violations.append("vendor_identity_leak")

    blocks = CODE_FENCE_RE.findall(target)
    code_targets = [body for _lang, body in blocks] if blocks else [target]
    for idx, snippet in enumerate(code_targets):
        for name, pat in STUB_PATTERNS:
            if pat.search(snippet):
                violations.append(f"{name}@block{idx}")
        if blocks and EMPTY_JS_FN_RE.search(snippet):
            violations.append(f"empty_js_function@block{idx}")

    # Deduplicate while preserving order
    dedup = list(dict.fromkeys(violations))
    return StubAuditResult(clean=len(dedup) == 0, violations=dedup, code_blocks_checked=len(blocks))


def normalize_assistant_thinking(content: str, *, require_think: bool = True) -> str | None:
    """Normalize assistant content to exact `Qwen3.5-4B` inline `<think>\n...\n</think>\n\n...` format.

    Returns `None` if `require_think=True` and the message lacks a closed `<think>...</think>` or non-empty answer.
    """
    parsed = parse_think_response(content)
    if parsed.has_think_close:
        if not parsed.answer:
            return None
        if parsed.thought:
            return f"<think>\n{parsed.thought}\n</think>\n\n{parsed.answer}"
        if require_think:
            return None
        return f"<think>\n\n</think>\n\n{parsed.answer}"
    if require_think:
        return None
    ans = (content or "").strip()
    if not ans:
        return None
    return f"<think>\n\n</think>\n\n{ans}"


def validate_training_conversation(
    messages: list[dict[str, Any]],
    *,
    require_think_on_last: bool = True,
    min_thought_chars: int = 24,
    max_total_chars: int = 20000,
    check_stubs: bool = True,
) -> tuple[bool, str, list[dict[str, str]]]:
    """Validate and normalize a multi-turn conversation for `Qwen3.5-4B` SFT/OPSD."""
    if not messages or len(messages) < 2:
        return False, "too_few_turns", []

    cleaned: list[dict[str, str]] = []
    total_chars = 0
    for m in messages:
        role = str(m.get("role") or m.get("from") or "").strip().lower()
        if role in ("human", "user"):
            role = "user"
        elif role in ("gpt", "assistant", "model"):
            role = "assistant"
        elif role == "system":
            role = "system"
        else:
            return False, f"unsupported_role:{role}", []

        content = str(m.get("content") or m.get("value") or "").strip()
        if not content:
            return False, f"empty_content:{role}", []
        total_chars += len(content)
        if total_chars > max_total_chars:
            return False, "too_long_chars", []
        cleaned.append({"role": role, "content": content})

    if cleaned[-1]["role"] != "assistant":
        return False, "last_turn_not_assistant", []

    # Verify alternating user/assistant after optional system prompt
    start = 1 if cleaned[0]["role"] == "system" else 0
    if start >= len(cleaned) or cleaned[start]["role"] != "user":
        return False, "missing_initial_user", []
    for i in range(start, len(cleaned)):
        expected = "user" if (i - start) % 2 == 0 else "assistant"
        if cleaned[i]["role"] != expected:
            return False, f"non_alternating_at_{i}", []

    # Check final assistant turn thinking + anti-stub
    last_idx = len(cleaned) - 1
    last_raw = cleaned[last_idx]["content"]
    norm_last = normalize_assistant_thinking(last_raw, require_think=require_think_on_last)
    if norm_last is None:
        return False, "malformed_or_missing_think", []
    parsed_last = parse_think_response(norm_last)
    if require_think_on_last and len(parsed_last.thought) < min_thought_chars:
        return False, "thought_too_short", []

    if check_stubs:
        for i, m in enumerate(cleaned):
            if m["role"] == "assistant":
                audit = audit_code_stubs(m["content"], check_prose_for_vendor_leak=True)
                if not audit.clean:
                    return False, f"stub_or_leak:{','.join(audit.violations)}@turn{i}", []

    # Normalize assistant turns: keep <think> on final turn, strip <think> on earlier turns
    # (exact match with Qwen/Qwen3.5-4B native chat_template.jinja!)
    out: list[dict[str, str]] = []
    for i, m in enumerate(cleaned):
        if m["role"] == "assistant":
            if i == last_idx:
                out.append({"role": "assistant", "content": norm_last})
            else:
                p = parse_think_response(m["content"])
                ans = p.answer if p.has_think_close else m["content"]
                if not ans:
                    return False, f"empty_prior_assistant@{i}", []
                out.append({"role": "assistant", "content": ans})
        else:
            out.append(m)

    return True, "ok", out


def format_qwen35_messages_for_sft(
    tokenizer: Any,
    messages: list[dict[str, str]],
    *,
    enable_thinking: bool = True,
) -> tuple[str, str]:
    """Render `(prompt_text, full_text)` using `Qwen/Qwen3.5-4B`'s exact `chat_template`.

    Returns:
      - `prompt_text`: everything up to `<|im_start|>assistant\n` (plus `<think>\n` if `enable_thinking`,
        WAIT: we mask up to `<|im_start|>assistant\n` so the model learns BOTH `<think>\n...` and `</think>`!)
      - `full_text`: full chat-templated conversation including the final assistant `<think>...</think>\n\n...<|im_end|>`.
    """
    assert messages and messages[-1]["role"] == "assistant"
    prefix_msgs = messages[:-1]
    full_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=enable_thinking,
    )
    # Prompt boundary ends right at `<|im_start|>assistant\n` so loss trains on full `<think>...\n</think>\n\nanswer<|im_end|>`
    prompt_with_think = tokenizer.apply_chat_template(
        prefix_msgs,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
    marker = "<|im_start|>assistant\n"
    idx = prompt_with_think.rfind(marker)
    if idx != -1:
        prompt_text = prompt_with_think[: idx + len(marker)]
    else:
        prompt_text = prompt_with_think
    return prompt_text, full_text
