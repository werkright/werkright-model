"""Fine-tunes a pretrained encoder end to end to predict log yearly pay.

uv run python -m werkright_model.finetune --base TechWolf/JobBERT-v3 [--text] [--epochs 5]
--base scratch trains a small encoder with random weights, to measure what pretraining is worth.
"""

import argparse
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer, XLMRobertaConfig, XLMRobertaModel

from werkright_model.data import SEED, by_company, load
from werkright_model.metrics import report

# Hub kernels ship no build for older GPUs (Pascal), plain PyTorch layers run everywhere.
os.environ.setdefault("USE_HUB_KERNELS", "NO")
SCRATCH_TOKENIZER = "FacebookAI/xlm-roberta-base"


class Regressor(nn.Module):
    """Encoder, mean pooling over tokens, one linear output for standardized log pay."""

    def __init__(self, base: str, vocab_size: int):
        super().__init__()
        if base == "scratch":
            cfg = XLMRobertaConfig(vocab_size=vocab_size, hidden_size=256, num_hidden_layers=4, num_attention_heads=4, intermediate_size=1024, max_position_embeddings=514)
            self.enc = XLMRobertaModel(cfg)
        else:
            self.enc = AutoModel.from_pretrained(base)
        self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(self.enc.config.hidden_size, 1))

    def forward(self, ids, mask):
        h = self.enc(input_ids=ids, attention_mask=mask).last_hidden_state
        pooled = (h * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
        return self.head(pooled).squeeze(-1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--base", default="TechWolf/JobBERT-v3")
    ap.add_argument("--text", action="store_true", help="add the description, numbers removed")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", type=Path, default=Path("artifacts/finetune"))
    args = ap.parse_args()
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    scratch = args.base == "scratch"
    max_len = 256 if args.text else 64
    df = load(args.data, with_text=True)
    df["input"] = df.clean + " | " + df.country + " | " + df.location + (" | " + df.description if args.text else "")
    outer = by_company(df)
    inner = by_company(outer.train, test_size=0.1)
    fit, val, test = inner.train, inner.test, outer.test
    mu, sd = fit.y.mean(), fit.y.std()

    tok = AutoTokenizer.from_pretrained(SCRATCH_TOKENIZER if scratch else args.base)
    model = Regressor(args.base, tok.vocab_size).to(args.device)
    if not scratch:
        # The multilingual token table holds most of the weights, frozen it keeps training inside 8 GB.
        model.enc.embeddings.word_embeddings.weight.requires_grad_(False)
    enc_lr = 3e-4 if scratch else 3e-5
    opt = torch.optim.AdamW([
        {"params": [p for p in model.enc.parameters() if p.requires_grad], "lr": enc_lr},
        {"params": model.head.parameters(), "lr": 1e-3},
    ], weight_decay=0.01)
    batch = 8 if args.text else 32
    steps = args.epochs * (len(fit) // batch + 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[enc_lr, 1e-3], total_steps=steps, pct_start=0.1)
    loss_fn = nn.HuberLoss(delta=1.0)

    def encode(texts):
        return tok(texts, truncation=True, max_length=max_len, padding=True, return_tensors="pt").to(args.device)

    def predict(part):
        model.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(part), 128):
                e = encode(part.input.iloc[i:i + 128].tolist())
                out.append(model(e.input_ids, e.attention_mask).float().cpu().numpy())
        return np.concatenate(out) * sd + mu

    best, best_pred = float("inf"), None
    for epoch in range(args.epochs):
        model.train()
        order = np.random.permutation(len(fit))
        for i in range(0, len(order), batch):
            rows = fit.iloc[order[i:i + batch]]
            e = encode(rows.input.tolist())
            target = torch.tensor(((rows.y - mu) / sd).to_numpy(), dtype=torch.float32, device=args.device)
            loss = loss_fn(model(e.input_ids, e.attention_mask), target)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        score = report(f"epoch {epoch + 1} validation", val, predict(val))
        if score < best:
            best, best_pred = score, predict(test)
            args.out.mkdir(parents=True, exist_ok=True)
            torch.save({"state": model.state_dict(), "base": args.base, "mu": mu, "sd": sd, "max_len": max_len}, args.out / "model.pt")

    report(f"{args.base} ({'title + text' if args.text else 'title'}) TEST", test, best_pred, per_country=True)


if __name__ == "__main__":
    main()
