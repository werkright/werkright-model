"""Publishes a trained release to the private Hugging Face model repo and tags it with its version, the name the API
loads through WR_MODEL_REVISION.

HF_TOKEN=... uv run --no-sync python -m werkright_model.release [--repo werkright/pay-model]
The token is the fine grained `werkright-model` token (Bitwarden, Env/werkright), it can only write the werkright
organization. The repo stays private: weights, calibration and anchors are built from our data.
"""

import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

ENCODER_FILES = ["model.int8.onnx", "tokenizer.json"]
PAY_FILES = ["labels.f16.npy", "labels.json", "pca.json", "model.json", "levels.json", "calibration.json", "vectors.json", "meta.json"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="werkright/pay-model")
    ap.add_argument("--encoder-dir", type=Path, default=Path("artifacts/encoder"))
    ap.add_argument("--pay-dir", type=Path, default=Path("artifacts/pay"))
    args = ap.parse_args()
    api = HfApi(token=os.environ["HF_TOKEN"])
    info = api.model_info(args.repo)
    if not info.private:
        raise SystemExit(f"{args.repo} is public, releases only go into a private repo")
    meta = json.loads((args.pay_dir / "meta.json").read_text())
    version = meta["version"]
    with tempfile.TemporaryDirectory() as tmp:
        for name in ENCODER_FILES:
            shutil.copy(args.encoder_dir / name, Path(tmp) / name)
        for name in PAY_FILES:
            shutil.copy(args.pay_dir / name, Path(tmp) / name)
        commit = api.upload_folder(repo_id=args.repo, folder_path=tmp, commit_message=f"Release {version}: median error {meta['held_out_companies']['median_error']:.3f}, band coverage {meta['held_out_companies']['band_coverage']:.3f}")
    api.create_tag(args.repo, tag=version, revision=commit.oid)
    print(f"{args.repo} tagged {version} at {commit.oid}")


if __name__ == "__main__":
    main()
