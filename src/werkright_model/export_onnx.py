"""Exports the job title encoder to ONNX for the Rust API: transformer, mean pooling, JobBERT's anchor projection
(linear 768 to 1024 with tanh) and L2 normalization in one graph, plus a dynamic int8 copy for CPUs without VNNI.

uv run --no-sync python -m werkright_model.export_onnx [--out artifacts/encoder]
Both graphs are checked against sentence-transformers on real titles before they are written.
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from sentence_transformers import SentenceTransformer
from torch import nn

os.environ.setdefault("USE_HUB_KERNELS", "NO")
SAMPLES = ["Senior Java Developer (m/w/d)", "Pflegefachkraft in Teilzeit", "Data Scientist", "Projektleiter Hochbau", "Werkstudent Marketing", "Comptable confirmé"]


class TitleEncoder(nn.Module):
    def __init__(self, st: SentenceTransformer):
        super().__init__()
        self.transformer = st[0].auto_model
        anchor = next(iter(st[2].sub_modules["anchor"]))
        self.linear = anchor.linear
        self.activation = anchor.activation_function

    def forward(self, input_ids, attention_mask):
        hidden = self.transformer(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
        out = self.activation(self.linear(pooled))
        return nn.functional.normalize(out, dim=-1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", default="TechWolf/JobBERT-v3")
    ap.add_argument("--out", type=Path, default=Path("artifacts/encoder"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    st = SentenceTransformer(args.encoder, device="cpu")
    model = TitleEncoder(st).eval()
    tok = st.tokenizer
    enc = tok(SAMPLES, padding=True, truncation=True, max_length=64, return_tensors="pt")
    path = args.out / "model.onnx"
    with torch.no_grad():
        torch.onnx.export(
            model,
            (enc["input_ids"], enc["attention_mask"]),
            path,
            input_names=["input_ids", "attention_mask"],
            output_names=["embedding"],
            dynamic_axes={"input_ids": {0: "batch", 1: "tokens"}, "attention_mask": {0: "batch", 1: "tokens"}, "embedding": {0: "batch"}},
            opset_version=17,
            dynamo=False,
        )
    quantize_dynamic(path, args.out / "model.int8.onnx", weight_type=QuantType.QUInt8, per_channel=False)

    reference = st.encode(SAMPLES, normalize_embeddings=True)
    feeds = {"input_ids": enc["input_ids"].numpy(), "attention_mask": enc["attention_mask"].numpy()}
    for name in ["model.onnx", "model.int8.onnx"]:
        got = ort.InferenceSession(str(args.out / name), providers=["CPUExecutionProvider"]).run(None, feeds)[0]
        cos = (got * reference).sum(1)
        print(f"{name}: cosine to sentence-transformers min {cos.min():.4f}, size {(args.out / name).stat().st_size >> 20} MB")
        if cos.min() < (0.999 if name == "model.onnx" else 0.98):
            raise SystemExit(f"{name} does not match the reference encoder")
    tok.save_pretrained(args.out)
    (args.out / "encoder.json").write_text(json.dumps({"base": args.encoder, "max_length": 64, "dimensions": int(reference.shape[1]), "pooling": "mean", "projection": "anchor tanh", "normalize": True}, indent=2))


if __name__ == "__main__":
    main()
