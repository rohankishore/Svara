"""Dataset loader for svara-recorder exports (ZIP or extracted folder)."""

import csv
import io
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from audio import load_wav_bytes, wav_to_mel

PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"


def _read_source(data_path: Path) -> Tuple[List[dict], Dict[str, bytes]]:
    """Read metadata.csv rows and wav bytes from a .zip export or directory."""
    if data_path.is_file() and data_path.suffix.lower() == ".zip":
        with zipfile.ZipFile(data_path, "r") as zf:
            meta_bytes = zf.read("metadata.csv").decode("utf-8")
            rows = list(csv.DictReader(io.StringIO(meta_bytes)))
            wavs = {}
            for row in rows:
                fname = row["file"]
                zip_key = f"wavs/{fname}" if f"wavs/{fname}" in zf.namelist() else fname
                wavs[fname] = zf.read(zip_key)
        return rows, wavs

    if data_path.is_dir():
        meta_file = data_path / "metadata.csv"
        if not meta_file.exists():
            raise FileNotFoundError(f"metadata.csv not found in {data_path}")
        with meta_file.open("r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        wav_dir = data_path / "wavs" if (data_path / "wavs").is_dir() else data_path
        wavs = {row["file"]: (wav_dir / row["file"]).read_bytes() for row in rows}
        return rows, wavs

    raise FileNotFoundError(f"Data path not found: {data_path}")


class SvaraDataset(Dataset):
    """In-memory dataset of (text_ids, accent_id, mel) for small-scale testing."""

    def __init__(self, data_path: str | Path):
        rows, wavs = _read_source(Path(data_path))
        if not rows:
            raise ValueError(f"No recordings found in {data_path}")

        chars = sorted({ch for r in rows for ch in (r.get("text") or r.get("prompt") or "")})
        self.vocab: Dict[str, int] = {PAD_TOKEN: 0, UNK_TOKEN: 1}
        for ch in chars:
            if ch not in self.vocab:
                self.vocab[ch] = len(self.vocab)

        accents = sorted({(r.get("accent") or "standard").strip() for r in rows})
        self.accent_to_id: Dict[str, int] = {a: i for i, a in enumerate(accents)}

        self.items: List[Tuple[torch.Tensor, int, torch.Tensor]] = []
        for r in rows:
            text = (r.get("text") or r.get("prompt") or "").strip()
            accent = (r.get("accent") or "standard").strip()
            audio = load_wav_bytes(wavs[r["file"]])
            mel = wav_to_mel(audio)

            token_ids = [self.vocab.get(ch, 1) for ch in text] or [1]
            self.items.append((
                torch.tensor(token_ids, dtype=torch.long),
                self.accent_to_id[accent],
                torch.from_numpy(mel),
            ))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        return self.items[idx]


def collate_batch(batch):
    """Pad variable-length text and mel sequences into a training batch."""
    texts, accents, mels = zip(*batch)
    max_t = max(t.size(0) for t in texts)
    max_m = max(m.size(0) for m in mels)
    n_mels = mels[0].size(1)

    text_pad = torch.zeros(len(batch), max_t, dtype=torch.long)
    text_lens = torch.tensor([t.size(0) for t in texts], dtype=torch.long)
    mel_pad = torch.zeros(len(batch), max_m, n_mels, dtype=torch.float32)
    stop_pad = torch.zeros(len(batch), max_m, dtype=torch.float32)
    mel_mask = torch.zeros(len(batch), max_m, dtype=torch.float32)

    for i, (t, m) in enumerate(zip(texts, mels)):
        text_pad[i, : t.size(0)] = t
        L = m.size(0)
        mel_pad[i, :L] = m
        mel_mask[i, :L] = 1.0
        stop_pad[i, L - 1 :] = 1.0

    accent_ids = torch.tensor(accents, dtype=torch.long)
    return text_pad, text_lens, accent_ids, mel_pad, stop_pad, mel_mask
