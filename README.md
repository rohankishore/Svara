# Svara
<<<<<<< HEAD
A voice model built for Malayalam and its many accents, from *എന്തൂട്ടാ* to *എന്തര്*! The primary aim is to build an open-source, human-sounding Malayalam TTS system.
=======
A voice model built for Malayalam, and it's vast majority of accents, from *എന്തൂട്ടാ* to *എന്തര്* ! The primary aim here is to build a model which doesn't sound robot-like, or artificial. The entire project will be completely open-source, and free. 

# Progress
### 23 December 2026
Recorded few voice of mine, and is now building a TinySvaraTTS model.  Ran 40 epochs, and the voice was utter ass. 

## The Plan
Well, record as many audios as I can with transcripts, ideally in natural conversation. Currently aiming for 1 to 2 hours.
>>>>>>> 6c4ac508af54727cdcc85bcd4b15e63e27d7da11

## Contribute
Record Malayalam audio clips with transcripts and accent labels to help grow the dataset:
https://recordforsvara.vercel.app

## Repository Structure
```text
Svara/
├── colab/
│   ├── svara_parler_colab.ipynb     # Primary Google Colab fine-tuning & inference notebook
│   └── prepare_parler_dataset.py    # Converts svara_recordings.zip into a 44.1 kHz HF dataset
├── tiny/
│   ├── audio.py                     # Legacy mel-spectrogram + Griffin-Lim utilities
│   ├── dataset.py                   # Svara export loader (.zip or folder)
│   ├── model.py                     # TinySvaraTTS smoke-test architecture
│   ├── train.py                     # Smoke-test training script
│   └── synthesize.py                # Smoke-test synthesis script
├── training/
│   └── raw/                         # Place svara_recordings.zip here (gitignored)
├── requirements.txt
├── LICENSE
└── README.md
```

## Usage (Recommended: Colab + `indic-parler-tts`)
Because local CPU training of neural TTS is slow and `TinySvaraTTS` needs hours of data from scratch, Svara currently fine-tunes [`ai4bharat/indic-parler-tts`](https://huggingface.co/ai4bharat/indic-parler-tts) (Apache 2.0) on a free Google Colab T4 GPU. It uses a neural audio codec for human-like quality and maps your `accent` labels directly to natural-language style prompts.

1. **Export your recordings** from https://recordforsvara.vercel.app as `svara_recordings.zip` (containing `metadata.csv` with `file`, `text`/`prompt`, and `accent` columns, plus the `.wav` files).
2. **Open [colab/svara_parler_colab.ipynb](colab/svara_parler_colab.ipynb)** in Google Colab and switch runtime to **T4 GPU** (`Runtime -> Change runtime type -> T4 GPU`).
3. **Run the cells** to:
   - Test zero-shot Malayalam synthesis with `ai4bharat/indic-parler-tts`.
   - Upload `svara_recordings.zip` and convert it into a 44.1 kHz Hugging Face dataset with accent descriptions.
   - Fine-tune on your Svara recordings and generate `svara_finetuned.wav`.

*(Optional)* To prepare the Hugging Face dataset locally:
```bash
pip install datasets[audio] soundfile
python colab/prepare_parler_dataset.py --data training/raw/svara_recordings.zip
```

## Legacy Smoke-Test Prototype (`tiny/`)
The `tiny/` folder contains the minimal from-scratch `TinySvaraTTS` + Griffin-Lim prototype for quick local pipeline checks:
```bash
pip install -r requirements.txt
python tiny/train.py --data training/raw/svara_recordings.zip
python tiny/synthesize.py --text-file path/to/text.txt --accent standard
```

## Privacy
Voice recordings have their metadata stripped and contain no personal details about the speaker.

## License
- Svara's code is released under the **MIT License** (see [LICENSE](LICENSE)).
- Fine-tuned checkpoints based on `ai4bharat/indic-parler-tts` are subject to the **Apache 2.0 License** with attribution to AI4Bharat & Hugging Face.
