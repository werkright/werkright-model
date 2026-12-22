"""The job title encoder, the exported ONNX graph exactly as the API runs it."""

from pathlib import Path

import numpy as np


def onnx_encode(path: Path, texts: list[str]) -> np.ndarray:
    """The exported encoder exactly as the API runs it, so training sees the same vectors as production."""
    import onnxruntime as ort
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(path.parent)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    # One title per run: the int8 graph quantizes activations with one scale per batch, so a title's vector would
    # depend on its batch mates and their padding. Alone it is the same in training and in the API.
    out = []
    for text in texts:
        e = tok([text], truncation=True, max_length=64, return_tensors="np")
        out.append(session.run(None, {"input_ids": e["input_ids"].astype(np.int64), "attention_mask": e["attention_mask"].astype(np.int64)})[0])
    return np.concatenate(out)
