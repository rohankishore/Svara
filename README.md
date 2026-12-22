  
# Svara
A voice model built for Malayalam, and it's vast majority of accents, from *എന്തൂട്ടാ* to *എന്തര്* ! The primary aim here is to build a model which doesn't sound robot-like, or artificial. The entire project will be completely open-source, and free. 

# Progress
### 23 December 2026
Recorded few voice of mine, and is now building a TinySvaraTTS model. 

## The Plan
Well, record as many audios as I can with transcripts, ideally in natural conversation. Currently aiming for 1 to 2 hours.

## Contribute
You can record audio clips and contribute directly to Svara at https://recordforsvara.vercel.app.

## Usage

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Prepare the dataset
`train.py` expects a `.zip` export or an extracted folder containing:
- `metadata.csv` with `file`, `text` (or `prompt`), and optional `accent` columns
- `.wav` files listed in `file` (either at the root or inside a `wavs/` subfolder)

If you omit `--data`, `train.py` checks `svara_recordings.zip` and `data/raw` by default.

### 3. Train
```bash
python train.py --data training/raw/svara_recordings.zip
```

Optional flags:
- `--epochs` (default: `40`)
- `--batch-size` (default: `4`)
- `--lr` (default: `1e-3`)
- `--out` (default: `checkpoints/svara_tiny.pt`)

### 4. Synthesize
```bash
python synthesize.py --text "എന്തൂട്ടാ" --accent standard --out sample.wav
```

Optional flags:
- `--ckpt` (default: `checkpoints/svara_tiny.pt`)
- `--accent` (default: `standard`)
- `--out` (default: `sample.wav`)
- `--max-frames` (default: `400`)

### 5. Colab Fine-Tuning (`ai4bharat/indic-parler-tts`, Apache 2.0)
For human-sounding Malayalam speech with natural-language accent conditioning, open [colab/svara_parler_colab.ipynb](colab/svara_parler_colab.ipynb) in Google Colab (T4 GPU), upload `svara_recordings.zip`, and run the cells.

You can also prepare the 44.1 kHz Hugging Face dataset locally using [colab/prepare_parler_dataset.py](colab/prepare_parler_dataset.py):
```bash
python colab/prepare_parler_dataset.py --data training/raw/svara_recordings.zip
```

## Privacy
The voice recordings will have it's metadata stripped, and will contain NO details about the person recording. 

## License
The project at it's starting stage, is MIT License. But I haven't dipped my toes yet on the legalities of training an voice model, so it might change. But nevertheless, this project will be open-source.
