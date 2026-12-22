"""Publishes a trained release to the private Hugging Face model repo and tags it with its version, the name the API
loads through WR_MODEL_REVISION.

HF_TOKEN=... uv run --no-sync python -m werkright_model.release.publish [--repo werkright/pay-model] [--force "reason"]
The gate compares the new release with the newest tagged one: its 80 percent band must cover 75 to 85 percent of
held out ads, its median error may not be worse by more than half a point overall or by more than one point in a
country both releases measured on at least 500 ads. Both must hold out the same companies (meta `split`). `--force` publishes anyway and writes the reason into the commit.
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

COVERAGE_RANGE = (0.75, 0.85)
WORSE_OVERALL = 0.005
WORSE_COUNTRY = 0.01
GATE_COUNTRY_ADS = 500

ENCODER_FILES = ["model.int8.onnx", "tokenizer.json"]
# Releases before the day rate model have no freelance.json, before the IT head no it.json, before the
# word net no net files, the API loads them without.
OPTIONAL_FILES = ["freelance.json", "it.json", "fields.json", "fields.bin", "paytext.json", "paytext.bin", "net.json", "net_keys.u64", "net_rows.i8", "net.f32"]
PAY_FILES = ["labels.f16.npy", "labels.json", "pca.json", "model.json", "levels.json", "calibration.json", "vectors.json", "meta.json", "knn_vectors.f16", "knn_y.f32", "knn_country.u8", "knn_projection.f32", "knn_mean.f32"]


def live_meta(api: HfApi, repo: str) -> dict | None:
    """meta.json of the newest tagged release, the one a deploy would replace. Versions are timestamps."""
    tags = sorted(t.name for t in api.list_repo_refs(repo).tags)
    if not tags:
        return None
    return json.loads(Path(api.hf_hub_download(repo, "meta.json", revision=tags[-1])).read_text())


def gate(new: dict, live: dict | None) -> list[str]:
    """Reasons the new release is worse than the live one, empty when it may go out."""
    held = new["held_out_companies"]
    problems = []
    low, high = COVERAGE_RANGE
    if not low <= held["band_coverage"] <= high:
        problems.append(f"band covers {held['band_coverage']:.3f} of held out ads, outside {low} to {high}")
    if live is None:
        return problems
    if live.get("split") != new.get("split"):
        problems.append(f"live release {live['version']} held out other companies (split {live.get('split', 'shuffled')}), its errors do not compare")
        return problems
    before = live["held_out_companies"]
    if held["median_error"] > before["median_error"] + WORSE_OVERALL:
        problems.append(f"median error {held['median_error']:.3f}, live release {live['version']} has {before['median_error']:.3f}")
    for country, now in held.get("countries", {}).items():
        was = before.get("countries", {}).get(country)
        # Below this many held out ads a country's error moves by points between two draws of companies.
        if not was or min(now["ads"], was["ads"]) < GATE_COUNTRY_ADS:
            continue
        if now["median_error"] > was["median_error"] + WORSE_COUNTRY:
            problems.append(f"{country} median error {now['median_error']:.3f}, live release has {was['median_error']:.3f}")
    return problems


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="werkright/pay-model")
    ap.add_argument("--encoder-dir", type=Path, default=Path("artifacts/encoder"))
    ap.add_argument("--pay-dir", type=Path, default=Path("artifacts/pay"))
    ap.add_argument("--force", default="", help="publish despite the gate, with this reason")
    args = ap.parse_args()
    api = HfApi(token=os.environ["HF_TOKEN"])
    info = api.model_info(args.repo)
    if not info.private:
        raise SystemExit(f"{args.repo} is public, releases only go into a private repo")
    meta = json.loads((args.pay_dir / "meta.json").read_text())
    version = meta["version"]
    live = live_meta(api, args.repo)
    problems = gate(meta, live)
    for problem in problems:
        print("gate:", problem)
    if problems and not args.force:
        raise SystemExit(f"release {version} not published, pass --force with a reason to override")
    with tempfile.TemporaryDirectory() as tmp:
        for name in ENCODER_FILES:
            shutil.copy(args.encoder_dir / name, Path(tmp) / name)
        for name in PAY_FILES + [f for f in OPTIONAL_FILES if (args.pay_dir / f).exists()]:
            shutil.copy(args.pay_dir / name, Path(tmp) / name)
        commit = api.upload_folder(repo_id=args.repo, folder_path=tmp, commit_message=f"Release {version}: median error {meta['held_out_companies']['median_error']:.3f}, band coverage {meta['held_out_companies']['band_coverage']:.3f}" + (f", gate overridden: {args.force}" if problems else ""))
    api.create_tag(args.repo, tag=version, revision=commit.oid)
    print(f"{args.repo} tagged {version} at {commit.oid}")


if __name__ == "__main__":
    main()
