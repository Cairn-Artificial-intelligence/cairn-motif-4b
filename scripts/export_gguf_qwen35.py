#!/usr/bin/env python3
"""Merge Motif-4B LoRA into Apache-2.0 Qwen/Qwen3.5-4B and export Q4_K_M / Q6_K GGUF + Ollama Modelfiles."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from motif_4b.identity_pack import CAIRN_SYSTEM_PROMPT_EN


def write_modelfile(dst: Path, gguf_filename: str) -> None:
    content = (
        f"FROM ./{gguf_filename}\n"
        f'SYSTEM """{CAIRN_SYSTEM_PROMPT_EN}"""\n'
        "PARAMETER temperature 0.6\n"
        "PARAMETER top_p 0.95\n"
        "PARAMETER num_ctx 8192\n"
    )
    dst.write_text(content, encoding="utf-8")


def main() -> int:
    p = argparse.ArgumentParser(description="Merge Motif-4B LoRA and export Qwen3.5-4B GGUF")
    p.add_argument("--base-model", default="Qwen/Qwen3.5-4B")
    p.add_argument("--adapter-path", required=True)
    p.add_argument("--llama-cpp-dir", required=True, help="Path to llama.cpp checkout containing convert_hf_to_gguf.py")
    p.add_argument("--quantize-bin", required=True, help="Path to llama-quantize binary")
    p.add_argument("--out-dir", default="runs/motif_4b_gguf")
    p.add_argument("--quants", nargs="+", default=["Q4_K_M", "Q6_K"])
    args = p.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    merged_dir = out_dir / "merged_hf"
    if merged_dir.exists():
        shutil.rmtree(merged_dir)

    print(f"[merge] Loading text-only {args.base_model} + {args.adapter_path}...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    base = AutoModelForCausalLM.from_pretrained(
        args.base_model, torch_dtype=torch.float16, device_map="cpu", trust_remote_code=True, low_cpu_mem_usage=True
    )
    model = PeftModel.from_pretrained(base, args.adapter_path)
    merged = model.merge_and_unload()
    merged.save_pretrained(merged_dir, safe_serialization=True)
    tok.save_pretrained(merged_dir)

    f16_gguf = out_dir / "motif-4b-f16.gguf"
    conv_py = Path(args.llama_cpp_dir) / "convert_hf_to_gguf.py"
    subprocess.run([sys.executable, str(conv_py), str(merged_dir), "--outfile", str(f16_gguf), "--outtype", "f16"], check=True)

    for q in args.quants:
        qp = out_dir / f"motif-4b-{q}.gguf"
        subprocess.run([args.quantize_bin, str(f16_gguf), str(qp), q], check=True)
        write_modelfile(out_dir / f"Modelfile.{q}", qp.name)
        print(f"[gguf] Exported {qp} ({qp.stat().st_size / 1e9:.2f} GB)", flush=True)

    f16_gguf.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
