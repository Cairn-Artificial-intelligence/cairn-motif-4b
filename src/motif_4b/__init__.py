"""Cairn Motif-4B Thinking (CAIRN-TR-2026-05) on Apache-2.0 Qwen/Qwen3.5-4B."""

from .anti_stub import (
    StubAuditResult,
    ThinkParseResult,
    audit_code_stubs,
    format_qwen35_messages_for_sft,
    parse_think_response,
    validate_training_conversation,
)

__all__ = [
    "StubAuditResult",
    "ThinkParseResult",
    "audit_code_stubs",
    "format_qwen35_messages_for_sft",
    "parse_think_response",
    "validate_training_conversation",
]
