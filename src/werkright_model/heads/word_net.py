"""The word net, a small neural net over the words of an ad's title and description that predicts log yearly pay next
to the LightGBM trees. A release averages its answer with theirs, the API runs it in Rust.

Inputs are the title's words, word pairs and character 3 to 5 grams and the description's words and word pairs, plus one
row per value of the pay model's categories. An n-gram has a row when at least MIN_ADS training ads hold it, the
release ships its FNV hash as the key. Hashing every n-gram into a fixed number of rows instead cost 0.4 points, the
rare ones drown the others. Each of the three n-gram groups counts as (1 + ln count) * idf at unit length. Next to
them go the wage levels, the asked years of experience and the title vector. The rows sum to HIDDEN numbers, then a
layer of LAYER and the output. SEEDS nets are trained and averaged.

Pay must not be read from the text, so `cut` takes out WINDOW characters around every digit and currency sign and the
title loses its digits. The API does the same before it reads the words.

Files are net.json (sizes, scaling, category offsets, blend), net_keys.u64 (the n-grams' hashes in row order),
net_rows.i8 (the rows of all seeds, one byte a weight) and net.f32 (idf, the byte weights' scales, the layers).
"""

import json
import re
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.sparse import csr_matrix

from werkright_model.heads.fields import WORD, fnv

HIDDEN, LAYER, SEEDS = 128, 128, 3
TEXT_CHARS, WINDOW = 3000, 80
MIN_ADS, MIN_CODE_ADS = 30, 5
MAX_EPOCHS = 8
WORKERS = 8
GROUPS = 3
DENSE = ["wage_region", "wage_country", "wage_occupation"]
TRIGGER = re.compile(r"\d|[€£$]|\b(?:EUR|GBP|CHF)\b")
DIGIT = re.compile(r"\d")

hashed = lru_cache(maxsize=1 << 20)(fnv)


def cut(text: str) -> str:
    """The text without WINDOW characters on both sides of every digit, currency sign and currency code."""
    out, at = [], 0
    for m in TRIGGER.finditer(text):
        start = m.start() - WINDOW
        if start > at:
            out.append(text[at:start])
        out.append(" ")
        at = m.end() + WINDOW
    out.append(text[at:])
    return "".join(out)


def words(text: str, part: str) -> list[str]:
    found = WORD.findall(text.lower())
    return [f"{part}w:{w}" for w in found] + [f"{part}w:{a} {b}" for a, b in zip(found, found[1:])]


def chars(text: str) -> list[str]:
    padded = [f" {w} " for w in WORD.findall(text.lower())]
    return [f"tc:{p[i : i + n]}" for p in padded for n in range(3, 6) for i in range(len(p) - n + 1)]


def keys(ad: tuple[str, str]) -> list[tuple[np.ndarray, np.ndarray]]:
    """Per n-gram group the hashes an ad holds and how often."""
    title, text = DIGIT.sub(" ", ad[0]), cut(ad[1][:TEXT_CHARS])
    groups = [words(title, "t"), chars(title), words(text, "d")]
    return [np.unique(np.array([hashed(g) for g in group], dtype=np.uint64), return_counts=True) for group in groups]


@dataclass
class Grams:
    """One n-gram group, the hashes found in at least MIN_ADS ads and how often each ad (a row) holds them."""

    keys: np.ndarray
    counts: csr_matrix


def grams(titles: pd.Series, texts: pd.Series) -> list[Grams]:
    ads = list(zip(titles, texts.fillna("")))
    with ProcessPoolExecutor(WORKERS) as pool:
        rows = list(pool.map(keys, ads, chunksize=500))
    out = []
    for g in range(GROUPS):
        ad = np.repeat(np.arange(len(ads)), [len(r[g][0]) for r in rows])
        found, n = np.concatenate([r[g][0] for r in rows]), np.concatenate([r[g][1] for r in rows])
        kept, held = np.unique(found, return_counts=True)
        kept = kept[held >= MIN_ADS]
        at = np.minimum(np.searchsorted(kept, found), len(kept) - 1)
        has = kept[at] == found
        out.append(Grams(kept, csr_matrix((n[has].astype(np.float32), (ad[has], at[has])), shape=(len(ads), len(kept)))))
    return out


def quantize(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    scale = np.maximum(np.abs(rows).max(axis=-1), 1e-12) / 127
    return np.rint(rows / scale[..., None]).astype(np.int8), scale.astype(np.float32)


class Layers(torch.nn.Module):
    def __init__(self, rows: int, dense: int):
        super().__init__()
        self.rows = torch.nn.EmbeddingBag(rows, HIDDEN, mode="sum")
        torch.nn.init.normal_(self.rows.weight, 0, 0.05)
        self.dense = torch.nn.Linear(dense, HIDDEN)
        self.layer = torch.nn.Linear(HIDDEN, LAYER)
        self.out = torch.nn.Linear(LAYER, 1)

    def forward(self, bag: tuple[torch.Tensor, torch.Tensor, torch.Tensor], dense: torch.Tensor) -> torch.Tensor:
        drop = torch.nn.functional.dropout
        x = self.rows(bag[0], bag[1], per_sample_weights=bag[2]) + self.dense(dense)
        x = self.layer(drop(torch.relu(x), 0.3, self.training))
        return self.out(drop(torch.relu(x), 0.2, self.training)).squeeze(1)


@dataclass
class Inputs:
    """What the net reads, for every ad of the data frame it was made from."""

    groups: list[Grams]
    codes: np.ndarray
    wages: np.ndarray
    experience: np.ndarray
    titles: np.ndarray

    def __getitem__(self, ix: np.ndarray) -> "Inputs":
        return Inputs([Grams(g.keys, g.counts[ix]) for g in self.groups], self.codes[ix], self.wages[ix], self.experience[ix], self.titles[ix])


def inputs(df: pd.DataFrame, emb: np.ndarray, levels: dict[str, list[str]], wages: pd.DataFrame, groups: list[Grams]) -> Inputs:
    codes = np.column_stack([pd.Categorical(df[c], categories=v).codes for c, v in levels.items()]).astype(np.int64)
    return Inputs(groups, codes, wages[DENSE].to_numpy(dtype=np.float32), df.experience_years.to_numpy(dtype=np.float32, na_value=np.nan), emb.astype(np.float32))


class Net:
    """SEEDS nets trained on `x` and `y` (log pay). `watch` holds other ads, their predictions after every epoch are
    in `watched`."""

    def __init__(self, x: Inputs, y: np.ndarray, sizes: list[int], epochs: int, watch: Inputs | None = None, seeds: int = SEEDS):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        ads = [np.bincount(g.counts.indices, minlength=len(g.keys)) for g in x.groups]
        self.keys = np.concatenate([g.keys[a >= MIN_ADS] for g, a in zip(x.groups, ads)])
        # Row of every column of a group, -1 for an n-gram too few training ads hold.
        starts = np.cumsum([0] + [np.sum(a >= MIN_ADS) for a in ads])
        self.columns = [np.where(a >= MIN_ADS, start + np.cumsum(a >= MIN_ADS) - 1, -1) for a, start in zip(ads, starts)]
        self.offsets = [len(self.keys) + int(o) for o in np.cumsum([0] + sizes[:-1])]
        width = len(self.keys) + sum(sizes)
        self.idf = np.zeros(width, dtype=np.float32)
        kept = np.concatenate([a[a >= MIN_ADS] for a in ads])
        self.idf[: len(kept)] = np.log((1 + len(y)) / (1 + kept)) + 1
        for offset, size, codes in zip(self.offsets, sizes, x.codes.T):
            self.idf[offset : offset + size] = np.bincount(codes[codes >= 0], minlength=size) >= MIN_CODE_ADS
        self.wage_mean, self.wage_std = np.nanmean(x.wages, axis=0), np.nanstd(x.wages, axis=0)
        self.mean, self.std = float(y.mean()), float(y.std())
        rows, dense = self.rows(x), self.dense(x)
        target = torch.tensor((y - self.mean) / self.std, dtype=torch.float32, device=self.device)
        seen = None if watch is None else (self.rows(watch), self.dense(watch))
        self.watched = None if watch is None else np.zeros((epochs, len(watch.codes)))
        self.nets = []
        for seed in range(seeds):
            torch.manual_seed(seed)
            order = np.random.RandomState(seed)
            net = Layers(width, dense.shape[1]).to(self.device)
            step = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-3)
            for epoch in range(epochs):
                net.train()
                size, ix = 256 * 2 ** min(epoch, 4), order.permutation(len(y))
                for i in range(0, len(ix), size):
                    k = np.sort(ix[i : i + size])
                    loss = torch.nn.functional.l1_loss(net(self.bag(rows, k), dense[k]), target[k])
                    step.zero_grad()
                    loss.backward()
                    step.step()
                if seen is not None:
                    self.watched[epoch] += self.run(net, *seen) / seeds
            self.nets.append(self.pack(net))

    def rows(self, x: Inputs) -> csr_matrix:
        """The filled rows of every ad and their values."""
        cols, vals, ads = [], [], []
        for g, columns in zip(x.groups, self.columns):
            at = columns[g.counts.indices]
            has = at >= 0
            ad = np.repeat(np.arange(g.counts.shape[0]), np.diff(g.counts.indptr))[has]
            v = (1 + np.log(g.counts.data[has])) * self.idf[at[has]]
            norm = np.sqrt(np.bincount(ad, v * v, minlength=g.counts.shape[0]))
            cols.append(at[has])
            vals.append(v / norm[ad])
            ads.append(ad)
        for offset, codes in zip(self.offsets, x.codes.T):
            has = np.flatnonzero(codes >= 0)
            has = has[self.idf[offset + codes[has]] > 0]
            cols.append(offset + codes[has])
            vals.append(np.ones(len(has)))
            ads.append(has)
        where = (np.concatenate(ads), np.concatenate(cols))
        return csr_matrix((np.concatenate(vals).astype(np.float32), where), shape=(len(x.codes), len(self.idf)))

    def dense(self, x: Inputs) -> torch.Tensor:
        wages = np.nan_to_num((x.wages - self.wage_mean) / self.wage_std)
        years = np.column_stack([np.nan_to_num(x.experience) / 10, np.isnan(x.experience)])
        return torch.from_numpy(np.column_stack([wages, years, x.titles]).astype(np.float32)).to(self.device)

    def bag(self, rows: csr_matrix, ix: np.ndarray | slice) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        m = rows[ix]
        return tuple(torch.from_numpy(a).to(self.device) for a in (m.indices.astype(np.int64), m.indptr[:-1].astype(np.int64), m.data))

    def run(self, net: Layers, rows: csr_matrix, dense: torch.Tensor) -> np.ndarray:
        net.eval()
        with torch.no_grad():
            parts = [net(self.bag(rows, slice(i, i + 2048)), dense[i : i + 2048]).cpu().numpy() for i in range(0, rows.shape[0], 2048)]
        return np.concatenate(parts).astype(float) * self.std + self.mean

    def pack(self, net: Layers) -> Layers:
        """The net with its rows rounded to the bytes the release ships, so every number measured is the shipped one."""
        weight = net.rows.weight.detach().cpu().numpy() * (self.idf > 0)[:, None]
        small, scale = quantize(weight)
        net.small, net.scale = small, scale
        net.rows.weight.data = torch.from_numpy(small * scale[:, None])
        return net.cpu()

    def predict(self, x: Inputs) -> np.ndarray:
        rows, dense = self.rows(x), self.dense(x)
        out = np.zeros(rows.shape[0])
        for net in self.nets:
            out += self.run(net.to(self.device), rows, dense) / len(self.nets)
            net.cpu()
        return out

    def write(self, out: Path, categories: list[str], blend: float, widths: dict[str, float]) -> dict:
        self.keys.astype("<u8").tofile(out / "net_keys.u64")
        np.stack([n.small for n in self.nets], axis=1).tofile(out / "net_rows.i8")
        flat = lambda t: t.detach().numpy().ravel()
        parts = [self.idf, np.stack([n.scale for n in self.nets], axis=1).ravel()]
        for n in self.nets:
            # Weights go input by input, so the API adds one row per input number.
            parts += [flat(n.dense.weight.T), flat(n.dense.bias), flat(n.layer.weight.T), flat(n.layer.bias), flat(n.out.weight), flat(n.out.bias)]
        np.concatenate(parts).astype("<f4").tofile(out / "net.f32")
        spec = {
            "ngrams": len(self.keys), "rows": len(self.idf), "seeds": len(self.nets), "hidden": HIDDEN, "layer": LAYER,
            "text_chars": TEXT_CHARS, "window": WINDOW, "categories": categories, "offsets": self.offsets,
            "wage_mean": self.wage_mean.tolist(), "wage_std": self.wage_std.tolist(), "mean": self.mean, "std": self.std,
            # Weight of the net's log pay in the estimate, the trees have the rest, and the ranges around the blend.
            "blend": blend, "calibration": widths,
        }
        (out / "net.json").write_text(json.dumps(spec))
        return {k: spec[k] for k in ("ngrams", "seeds", "blend")}


def pick_epochs(x: Inputs, y: np.ndarray, sizes: list[int], cal: Inputs, cal_y: np.ndarray) -> int:
    """The number of epochs with the lowest median error on the calibration companies."""
    watched = Net(x, y, sizes, MAX_EPOCHS, cal).watched
    errors = np.median(np.abs(np.exp(watched - cal_y) - 1), axis=1)
    print("word net, calibration error by epoch", (errors * 100).round(2).tolist())
    return int(errors.argmin()) + 1
