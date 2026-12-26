#!/usr/bin/env python3
"""CLI to stream and build the 75/25 Motif-4B Frontier-Teacher `<think>` SFT dataset."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from motif_4b.dataset_builder import build_blended_dataset_streaming


def main() -> int:
    p = argparse.ArgumentParser(description="Build 75/25 Frontier-Teacher <think> dataset for Cairn Motif-4B")
    p.add_argument("--total-examples", type=int, default=12000, help="Target number of training examples (10k-20k recommended)")
    p.add_argument("--val-examples", type=int, default=200, help="Held-out validation examples")
    p.add_argument("--max-chars", type=int, default=16000, help="Max total conversation characters (prevents </think> truncation)")
    p.add_argument("--max-tokens-hint", type=int, default=3800, help="Max token hint when dataset provides num_tokens")
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--out-dir", default="data/motif_4b_think_12k")
    args = p.parse_args()

    manifest = build_blended_dataset_streaming(
        total_examples=args.total_examples,
        val_examples=args.val_examples,
        out_dir=args.out_dir,
        max_chars=args.max_chars,
        max_tokens_hint=args.max_tokens_hint,
        seed=args.seed,
    )
    print("\n=== Motif-4B Thinking Dataset Manifest ===", flush=True)
    print(json.dumps(manifest, indent=2, ensure_ascii=False), flush=True)
    sys.stdout.flush()
    sys.stderr.flush()
    # Hard-exit so lingering datasets/fsspec/httpx background streaming threads cannot
    # deadlock Python interpreter teardown (root cause of Kaggle v1's Errno 9 hang at t=88s).
    os._exit(0)


if __name__ == "__main__":
    raise SystemExit(main())
