"""Convert a svara-recorder export (.zip or folder) into a Hugging Face dataset for Indic Parler-TTS."""

import argparse
import csv
import io
import zipfile
from pathlib import Path

from datasets import Audio, Dataset, DatasetDict


def build_description(accent: str) -> str:
    """Turn an accent label into a natural-language style description for Parler-TTS."""
    cleaned = (accent or "standard").strip()
    if not cleaned or cleaned.lower() == "standard":
        return "A Malayalam speaker speaks naturally and clearly in a quiet room with high audio quality."
    return (
        f"A Malayalam speaker with a {cleaned} accent speaks naturally and clearly "
        "in a quiet room with high audio quality."
    )


def load_svara_records(data_path: Path, wav_out_dir: Path):
    """Extract wavs (if zipped) and return records for Hugging Face Dataset."""
    wav_out_dir.mkdir(parents=True, exist_ok=True)
    records = []

    if data_path.is_file() and data_path.suffix.lower() == ".zip":
        with zipfile.ZipFile(data_path, "r") as zf:
            meta_bytes = zf.read("metadata.csv").decode("utf-8")
            rows = list(csv.DictReader(io.StringIO(meta_bytes)))
            names = set(zf.namelist())
            for row in rows:
                fname = row["file"]
                zip_key = f"wavs/{fname}" if f"wavs/{fname}" in names else fname
                out_wav = wav_out_dir / Path(fname).name
                out_wav.write_bytes(zf.read(zip_key))
                text = (row.get("text") or row.get("prompt") or "").strip()
                if not text:
                    continue
                records.append(
                    {
                        "audio": str(out_wav),
                        "text": text,
                        "accent": (row.get("accent") or "standard").strip(),
                        "text_description": build_description(row.get("accent", "standard")),
                    }
                )
        return records

    if data_path.is_dir():
        meta_file = data_path / "metadata.csv"
        if not meta_file.exists():
            raise FileNotFoundError(f"metadata.csv not found in {data_path}")
        wav_dir = data_path / "wavs" if (data_path / "wavs").is_dir() else data_path
        with meta_file.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                text = (row.get("text") or row.get("prompt") or "").strip()
                if not text:
                    continue
                records.append(
                    {
                        "audio": str(wav_dir / row["file"]),
                        "text": text,
                        "accent": (row.get("accent") or "standard").strip(),
                        "text_description": build_description(row.get("accent", "standard")),
                    }
                )
        return records

    raise FileNotFoundError(f"Data path not found: {data_path}")


def main():
    parser = argparse.ArgumentParser(description="Prepare Svara dataset for Indic Parler-TTS.")
    parser.add_argument("--data", default="training/raw/svara_recordings.zip", help="Path to svara_recordings.zip or folder")
    parser.add_argument("--out", default="data/parler_dataset", help="Output directory for HF DatasetDict")
    parser.add_argument("--val-ratio", type=float, default=0.1, help="Validation split fraction")
    args = parser.parse_args()

    out_dir = Path(args.out)
    records = load_svara_records(Path(args.data), out_dir / "wavs")
    if not records:
        raise ValueError(f"No valid recordings found in {args.data}")

    ds = Dataset.from_list(records).cast_column("audio", Audio(sampling_rate=44100))
    if len(ds) >= 5 and args.val_ratio > 0:
        split = ds.train_test_split(test_size=max(1, int(len(ds) * args.val_ratio)), seed=42)
        ds_dict = DatasetDict({"train": split["train"], "validation": split["test"]})
    else:
        ds_dict = DatasetDict({"train": ds, "validation": ds})

    ds_dict.save_to_disk(str(out_dir / "hf_dataset"))
    print(f"Saved dataset ({len(ds_dict['train'])} train, {len(ds_dict['validation'])} val) to {out_dir / 'hf_dataset'}")


if __name__ == "__main__":
    main()
