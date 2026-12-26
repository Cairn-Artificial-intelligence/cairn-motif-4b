#!/usr/bin/env python3
"""Honest Thinking (`max_new_tokens=4096`) Blind Evaluator for Cairn Motif-4B vs Base Qwen/Qwen3.5-4B."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("USE_HUB_KERNELS", "NO")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from motif_4b.anti_stub import parse_think_response
from motif_4b.eval_suite import BLIND_PROBES, score_probe_response
from motif_4b.identity_pack import CAIRN_SYSTEM_PROMPT_EN
from motif_4b.precision import has_native_bf16, single_gpu_device_map


def run_eval_for_model(
    model_id: str,
    *,
    adapter_path: str | None = None,
    alias: str | None = None,
    max_new_tokens: int = 4096,
    temperature: float = 0.0,
    system_prompt: str | None = None,
    limit: int = 0,
) -> dict[str, Any]:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    dtype = torch.bfloat16 if has_native_bf16() else torch.float16
    dev_map = single_gpu_device_map()
    print(f"[eval] dtype={dtype} device_map={dev_map}", flush=True)
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=dtype, device_map=dev_map, trust_remote_code=True
        )
    except ValueError:
        from transformers import AutoModelForImageTextToText

        model = AutoModelForImageTextToText.from_pretrained(
            model_id, torch_dtype=dtype, device_map=dev_map, trust_remote_code=True
        )
    if adapter_path:
        model = PeftModel.from_pretrained(model, adapter_path)
        model = model.merge_and_unload()
    model.eval()
    dev = next(model.parameters()).device

    probes = BLIND_PROBES[:limit] if limit > 0 else BLIND_PROBES
    rows: list[dict[str, Any]] = []
    for probe in probes:
        msgs: list[dict[str, str]] = []
        if system_prompt:
            msgs.append({"role": "system", "content": system_prompt})
        last_full = ""
        tot_toks = 0
        for turn_text in probe.turns:
            msgs.append({"role": "user", "content": turn_text})
            prompt_str = tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True
            )
            enc = tok(prompt_str, return_tensors="pt", add_special_tokens=False)
            inp = enc["input_ids"].to(dev)
            with torch.no_grad():
                out = model.generate(
                    input_ids=inp,
                    attention_mask=enc["attention_mask"].to(dev),
                    max_new_tokens=max_new_tokens,
                    do_sample=(temperature > 0.0),
                    temperature=temperature if temperature > 0.0 else None,
                    pad_token_id=tok.pad_token_id or tok.eos_token_id,
                    eos_token_id=tok.eos_token_id,
                    use_cache=True,
                )
            gen_ids = out[0, inp.shape[1] :].detach().cpu().tolist()
            tot_toks += len(gen_ids)
            decoded = tok.decode(gen_ids, skip_special_tokens=True)
            # Prompt already ends with `<think>\n`, so prepend `<think>\n` for unified parser
            last_full = "<think>\n" + decoded if "<think>" not in decoded else decoded
            parsed = parse_think_response(last_full)
            # Prior assistant turn carries final answer cleanly (matching Qwen3.5 chat_template!)
            msgs.append({"role": "assistant", "content": parsed.answer if parsed.has_think_close else decoded})

        scored = score_probe_response(probe, last_full)
        scored["total_gen_tokens"] = tot_toks
        scored["final_output_preview"] = last_full[:600]
        rows.append(scored)
        print(
            f"  [{probe.probe_id:26s}] pass={str(scored['passed']):5s} think={str(scored['think_ok']):5s} "
            f"stub_clean={str(scored['stub_clean']):5s} toks={tot_toks:4d} reasons={scored['reasons']}",
            flush=True,
        )

    n = len(rows)
    return {
        "alias": alias or model_id,
        "model_id": model_id,
        "adapter_path": adapter_path,
        "n_probes": n,
        "pass_pct": round(100.0 * sum(r["passed"] for r in rows) / max(n, 1), 1),
        "think_ok_pct": round(100.0 * sum(r["think_ok"] for r in rows) / max(n, 1), 1),
        "stub_clean_pct": round(100.0 * sum(r["stub_clean"] for r in rows) / max(n, 1), 1),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "rows": rows,
    }


def run_eval_openai_compatible(
    base_url: str,
    model_name: str,
    *,
    alias: str | None = None,
    max_new_tokens: int = 2048,
    temperature: float = 0.0,
    system_prompt: str | None = None,
    timeout_sec: int = 300,
    limit: int = 0,
) -> dict[str, Any]:
    """Evaluate a local llama-server (`/v1/chat/completions`) endpoint on the exact 6-probe Thinking suite."""
    t0 = time.perf_counter()
    endpoint = base_url.rstrip("/") + "/chat/completions"
    probes = BLIND_PROBES[:limit] if limit > 0 else BLIND_PROBES
    rows: list[dict[str, Any]] = []
    tps_samples: list[float] = []

    for probe in probes:
        msgs: list[dict[str, str]] = []
        if system_prompt:
            msgs.append({"role": "system", "content": system_prompt})
        last_full = ""
        tot_toks = 0
        for turn_text in probe.turns:
            msgs.append({"role": "user", "content": turn_text})
            payload = {
                "model": model_name,
                "messages": msgs,
                "max_tokens": max_new_tokens,
                "temperature": temperature,
                "stream": False,
            }
            req = urllib.request.Request(
                endpoint,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json", "Authorization": "Bearer local-no-key"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            choice = (body.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            content = str(msg.get("content") or "")
            reasoning = str(msg.get("reasoning_content") or "")
            usage = body.get("usage") or {}
            n_toks = int(usage.get("completion_tokens") or 0)
            tot_toks += n_toks
            timings = body.get("timings") or {}
            if timings.get("predicted_per_second"):
                tps_samples.append(float(timings["predicted_per_second"]))

            if reasoning and "<think>" not in content:
                last_full = f"<think>\n{reasoning}\n</think>\n\n{content}"
            elif "<think>" not in content and "</think>" in content:
                last_full = "<think>\n" + content
            else:
                last_full = content

            parsed = parse_think_response(last_full)
            msgs.append({"role": "assistant", "content": parsed.answer if parsed.has_think_close else content})

        scored = score_probe_response(probe, last_full)
        scored["total_gen_tokens"] = tot_toks
        scored["final_output_preview"] = last_full[:600]
        rows.append(scored)
        print(
            f"  [{probe.probe_id:26s}] pass={str(scored['passed']):5s} think={str(scored['think_ok']):5s} "
            f"stub_clean={str(scored['stub_clean']):5s} toks={tot_toks:4d} reasons={scored['reasons']}",
            flush=True,
        )

    n = len(rows)
    return {
        "alias": alias or model_name,
        "model_id": model_name,
        "adapter_path": None,
        "openai_base_url": base_url,
        "n_probes": n,
        "pass_pct": round(100.0 * sum(r["passed"] for r in rows) / max(n, 1), 1),
        "think_ok_pct": round(100.0 * sum(r["think_ok"] for r in rows) / max(n, 1), 1),
        "stub_clean_pct": round(100.0 * sum(r["stub_clean"] for r in rows) / max(n, 1), 1),
        "mean_tok_per_s": round(sum(tps_samples) / max(len(tps_samples), 1), 2) if tps_samples else 0.0,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "rows": rows,
    }


def main() -> int:
    p = argparse.ArgumentParser(description="Evaluate Motif-4B vs Base Qwen/Qwen3.5-4B with <think> enabled")
    p.add_argument("--model", default="Qwen/Qwen3.5-4B")
    p.add_argument("--adapter-path", default="")
    p.add_argument("--openai-base-url", default="", help="Optional local llama-server OpenAI /v1 URL")
    p.add_argument("--alias", default="")
    p.add_argument("--max-new-tokens", type=int, default=4096)
    p.add_argument("--limit", type=int, default=0, help="Run only first N blind probes (0=all)")
    p.add_argument("--use-cairn-system", action="store_true")
    p.add_argument("--out-json", default="runs/eval_motif_4b/summary.json")
    args = p.parse_args()

    sys_prompt = CAIRN_SYSTEM_PROMPT_EN if args.use_cairn_system else None
    if args.openai_base_url:
        res = run_eval_openai_compatible(
            args.openai_base_url,
            args.model,
            alias=args.alias or None,
            max_new_tokens=args.max_new_tokens,
            system_prompt=sys_prompt,
            limit=args.limit,
        )
    else:
        res = run_eval_for_model(
            args.model,
            adapter_path=args.adapter_path or None,
            alias=args.alias or None,
            max_new_tokens=args.max_new_tokens,
            system_prompt=sys_prompt,
            limit=args.limit,
        )
    out = Path(args.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[done] {res['alias']}: pass={res['pass_pct']}% think={res['think_ok_pct']}% stub_clean={res['stub_clean_pct']}% -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
