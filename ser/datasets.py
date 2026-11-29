"""Akışlı veri kümeleri, pencereleme ve örnekleyiciler.

Uzun kayıtlar: eğitimde her epoch rastgele bir `max_window_seconds` kesiti (pencere etiketi
kaydın etiketinden miras alınır = zayıf etiket), değerlendirmede tüm pencereler; logitler kayıt
düzeyinde pencere uzunluğuyla ağırlıklı ortalanır. Metrikler pencere sayısıyla şişirilmez.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, Sampler

from .audio import SR, normalize, read_pcm


def window_bounds(n: int, win_s: float, hop_s: float) -> list[tuple[int, int]]:
    w, h = int(win_s * SR), int(hop_s * SR)
    if n <= w:
        return [(0, n)]
    starts = list(range(0, n - w + 1, h))
    if starts[-1] + w < n:
        starts.append(n - w)
    return [(s, s + w) for s in starts]


def n_samples_of(row) -> int:
    return int(round(float(row.used_seconds) * SR))


def eval_windows(df: pd.DataFrame, win_s: float, hop_s: float) -> pd.DataFrame:
    rows = []
    for i, r in enumerate(df.itertuples()):
        for a, b in window_bounds(n_samples_of(r), win_s, hop_s):
            rows.append((i, a, b))
    return pd.DataFrame(rows, columns=["utt", "a", "b"])


class TrainWaveDataset(Dataset):
    def __init__(self, df: pd.DataFrame, win_s: float, seed: int, augmenter=None):
        self.paths = df.audio_path.tolist()
        self.y = df.y.to_numpy()
        self.win = int(win_s * SR)
        self.seed = seed
        self.aug = augmenter
        self.epoch = 0

    def set_epoch(self, e: int):
        self.epoch = e

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        rng = np.random.default_rng([self.seed, self.epoch, int(i)])
        y = self._crop(read_pcm(self.paths[i]), rng)
        if self.aug is not None:
            y, _ = self.aug(y, rng)
            y = self._crop(y, rng)  # hız değişimi uzatmış olabilir
        return normalize(y), int(self.y[i]), int(i)

    def _crop(self, y, rng):
        if len(y) > self.win:
            a = int(rng.integers(0, len(y) - self.win + 1))
            y = y[a:a + self.win]
        return y


class EvalWaveDataset(Dataset):
    def __init__(self, df: pd.DataFrame, win_s: float, hop_s: float):
        self.paths = df.audio_path.tolist()
        self.y = df.y.to_numpy()
        self.wins = eval_windows(df, win_s, hop_s)

    def __len__(self):
        return len(self.wins)

    def __getitem__(self, j):
        u, a, b = self.wins.iloc[j]
        y = read_pcm(self.paths[u])[a:b]
        return normalize(y), int(self.y[u]), int(j)


def collate_waves(batch):
    waves, ys, idx = zip(*batch)
    n = max(len(w) for w in waves)
    x = torch.zeros(len(waves), n)
    m = torch.zeros(len(waves), n, dtype=torch.long)
    for i, w in enumerate(waves):
        x[i, :len(w)] = torch.from_numpy(w)
        m[i, :len(w)] = 1
    return x, m, torch.tensor(ys), torch.tensor(idx)


def aggregate_windows(win_logits: np.ndarray, wins: pd.DataFrame, n_utt: int) -> np.ndarray:
    """Pencere logitleri -> kayıt logitleri (pencere uzunluğuyla ağırlıklı ortalama)."""
    w = (wins.b - wins.a).to_numpy(dtype=np.float64)
    out = np.zeros((n_utt, win_logits.shape[1]))
    tot = np.zeros(n_utt)
    np.add.at(out, wins.utt.to_numpy(), win_logits * w[:, None])
    np.add.at(tot, wins.utt.to_numpy(), w)
    return out / np.maximum(tot, 1e-9)[:, None]


class BalancedSampler(Sampler):
    """Kaynak (korpus) dengeli örnekleme: korpus olasılığı ∝ n_c^T (T=1 örnek sayısıyla, T=0 eşit).

    `mode='count'` iken yerine koymadan düz permütasyon. Dağıtık eğitimde her süreç kendi dilimini
    alır. Epoch ve epoch içi konum checkpoint'e yazılır; sürdürmede kalan kısımdan devam edilir.
    """

    def __init__(self, corpus: np.ndarray, n_samples: int | None, seed: int, mode: str = "source_balanced",
                 temperature: float = 0.5, rank: int = 0, world: int = 1):
        self.corpus = np.asarray(corpus)
        self.n = int(n_samples or len(self.corpus))
        self.seed, self.mode, self.T = seed, mode, temperature
        self.rank, self.world = rank, world
        self.epoch, self.skip = 0, 0
        uniq, inv, cnt = np.unique(self.corpus, return_inverse=True, return_counts=True)
        p_c = cnt.astype(float) ** temperature
        p_c /= p_c.sum()
        self.p = p_c[inv] / cnt[inv]
        self.corpus_prob = dict(zip(uniq.tolist(), p_c.round(4).tolist()))

    def set_epoch(self, e: int, skip: int = 0):
        self.epoch, self.skip = e, skip

    def indices(self) -> np.ndarray:
        rng = np.random.default_rng([self.seed, self.epoch])
        if self.mode == "count":
            idx = rng.permutation(len(self.corpus))
            if self.n > len(idx):
                idx = np.concatenate([idx, rng.choice(len(self.corpus), self.n - len(idx))])
            idx = idx[: self.n]
        else:
            idx = rng.choice(len(self.corpus), size=self.n, replace=True, p=self.p)
        per = len(idx) // self.world
        return idx[self.rank * per:(self.rank + 1) * per]

    def __iter__(self):
        return iter(self.indices()[self.skip:].tolist())

    def __len__(self):
        return self.n // self.world - self.skip


def class_weights(y: np.ndarray, n_cls: int, kind: str = "clipped", clip: float = 3.0) -> torch.Tensor | None:
    if kind in (None, "none"):
        return None
    cnt = np.bincount(y, minlength=n_cls).astype(float)
    w = cnt.sum() / (n_cls * np.maximum(cnt, 1))
    w[cnt == 0] = 0.0
    if kind == "clipped":
        w = np.clip(w, 1.0 / clip, clip)
    return torch.tensor(w, dtype=torch.float32)
