#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Download released BRANQEL checkpoints, episode-disjoint splits, branch caches, and evaluation outputs from Hugging Face."""
from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download


def main() -> int:
    ap = argparse.ArgumentParser(description="Download BRANQEL checkpoints and benchmark splits from Hugging Face.")
    ap.add_argument("--repo-id", default="tinnel123/BRANQEL", help="Hugging Face repository ID.")
    ap.add_argument("--local-dir", default=".", help="Target root directory (populates checkpoints/, data/, results/).")
    args = ap.parse_args()

    dst = Path(args.local_dir).resolve()
    dst.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {args.repo_id} into {dst} ...")
    snapshot_download(
        repo_id=args.repo_id,
        repo_type="model",
        local_dir=str(dst),
        ignore_patterns=["README.md", "LICENSE", ".gitattributes"],
    )
    print("Download complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
