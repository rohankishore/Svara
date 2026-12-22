"""Synthesize a test WAV from a trained TinySvaraTTS checkpoint."""

import argparse
from pathlib import Path

import soundfile as sf
import torch

from audio import SAMPLE_RATE, mel_to_wav
from model import TinySvaraTTS


def main():
    parser = argparse.ArgumentParser(description="Generate speech from a TinySvaraTTS checkpoint.")
    parser.add_argument("--ckpt", default="checkpoints/svara_tiny.pt", help="Path to checkpoint")
    text_group = parser.add_mutually_exclusive_group(required=True)
    text_group.add_argument("--text", help="Malayalam or prompt text to synthesize")
    text_group.add_argument("--text-file", help="Path to UTF-8 text file to synthesize")
    parser.add_argument("--accent", default="standard", help="Accent label (e.g. standard, thrissur, tvm)")
    parser.add_argument("--out", default="sample.wav", help="Output WAV path")
    parser.add_argument("--max-frames", type=int, default=400, help="Maximum mel frames")
    args = parser.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    vocab = ckpt["vocab"]
    accent_to_id = ckpt["accent_to_id"]

    model = TinySvaraTTS(
        vocab_size=len(vocab),
        num_accents=len(accent_to_id),
        n_mels=ckpt["n_mels"],
        d_model=ckpt["d_model"],
        d_dec=ckpt["d_dec"],
    )
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    raw_text = Path(args.text_file).read_text(encoding="utf-8") if args.text_file else args.text
    token_ids = [vocab.get(ch, 1) for ch in raw_text.strip()] or [1]
    text_tensor = torch.tensor([token_ids], dtype=torch.long)
    accent_id = torch.tensor([accent_to_id.get(args.accent, 0)], dtype=torch.long)

    mel = model.generate(text_tensor, accent_id, max_frames=args.max_frames).numpy()
    audio = mel_to_wav(mel)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(out_path, audio, SAMPLE_RATE)
    print(f"Wrote {len(audio) / SAMPLE_RATE:.2f}s audio to {out_path}")


if __name__ == "__main__":
    main()
