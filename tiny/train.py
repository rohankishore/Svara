"""Train TinySvaraTTS on a small batch of svara-recorder clips."""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataset import SvaraDataset, collate_batch
from model import TinySvaraTTS


def _default_data_path() -> str:
    for candidate in ("training/raw/svara_recordings.zip", "svara_recordings.zip", "training/raw"):
        if Path(candidate).exists():
            return candidate
    return "training/raw/svara_recordings.zip"


def main():
    parser = argparse.ArgumentParser(description="Train TinySvaraTTS on local recordings.")
    parser.add_argument("--data", default=_default_data_path(), help="Path to svara_recordings.zip or extracted folder")
    parser.add_argument("--epochs", type=int, default=40, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--out", default="checkpoints/svara_tiny.pt", help="Output checkpoint path")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = SvaraDataset(args.data)
    loader = DataLoader(
        dataset,
        batch_size=min(args.batch_size, len(dataset)),
        shuffle=True,
        collate_fn=collate_batch,
    )

    model = TinySvaraTTS(
        vocab_size=len(dataset.vocab),
        num_accents=len(dataset.accent_to_id),
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    print(
        f"Loaded {len(dataset)} clips | vocab={len(dataset.vocab)} | "
        f"accents={list(dataset.accent_to_id.keys())} | device={device}"
    )

    model.train()
    for epoch in range(1, args.epochs + 1):
        total_loss = 0.0
        for text_pad, text_lens, accent_ids, mel_pad, stop_pad, mel_mask in loader:
            text_pad = text_pad.to(device)
            text_lens = text_lens.to(device)
            accent_ids = accent_ids.to(device)
            mel_pad = mel_pad.to(device)
            stop_pad = stop_pad.to(device)
            mel_mask = mel_mask.to(device)

            pred_mel, pred_stop = model(text_pad, text_lens, accent_ids, mel_pad)

            mel_err = F.l1_loss(pred_mel, mel_pad, reduction="none").mean(dim=-1)
            mel_loss = (mel_err * mel_mask).sum() / mel_mask.sum().clamp(min=1.0)

            stop_err = F.binary_cross_entropy_with_logits(pred_stop, stop_pad, reduction="none")
            stop_loss = (stop_err * mel_mask).sum() / mel_mask.sum().clamp(min=1.0)

            loss = mel_loss + 0.5 * stop_loss

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(loader)
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            print(f"Epoch {epoch:03d}/{args.epochs:03d} | loss={avg_loss:.4f}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "vocab": dataset.vocab,
            "accent_to_id": dataset.accent_to_id,
            "n_mels": model.n_mels,
            "d_model": model.d_model,
            "d_dec": model.d_dec,
        },
        out_path,
    )
    print(f"Saved checkpoint to {out_path}")


if __name__ == "__main__":
    main()
