"""Lightweight mel-spectrogram and Griffin-Lim utilities using numpy/scipy/soundfile."""

from math import gcd
import io
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly, stft, istft

SAMPLE_RATE = 16000
N_FFT = 1024
HOP_LENGTH = 256
WIN_LENGTH = 1024
N_MELS = 80
FMIN = 50.0
FMAX = 7600.0


def _hz_to_mel(hz: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def mel_filterbank(
    sr: int = SAMPLE_RATE,
    n_fft: int = N_FFT,
    n_mels: int = N_MELS,
    fmin: float = FMIN,
    fmax: float = FMAX,
) -> np.ndarray:
    """Build a triangular mel filterbank matrix of shape (n_mels, n_fft // 2 + 1)."""
    mels = np.linspace(_hz_to_mel(fmin), _hz_to_mel(fmax), n_mels + 2)
    hz = _mel_to_hz(mels)
    bins = np.floor((n_fft + 1) * hz / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)

    for i in range(n_mels):
        left, center, right = bins[i], bins[i + 1], bins[i + 2]
        if center > left:
            fb[i, left:center] = (np.arange(left, center) - left) / (center - left)
        if right > center:
            fb[i, center:right] = (right - np.arange(center, right)) / (right - center)

    # Slaney-style area normalization
    enorm = 2.0 / np.maximum(hz[2 : n_mels + 2] - hz[:n_mels], 1e-6)
    fb *= enorm[:, np.newaxis]
    return fb


_MEL_FB = mel_filterbank()


def load_wav_bytes(data: bytes, target_sr: int = SAMPLE_RATE) -> np.ndarray:
    """Decode WAV bytes to mono float32 audio resampled to target_sr."""
    audio, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != target_sr:
        g = gcd(sr, target_sr)
        audio = resample_poly(audio, target_sr // g, sr // g).astype(np.float32)
    peak = np.max(np.abs(audio))
    if peak > 0:
        audio = audio / max(peak, 1.0)
    return audio


def wav_to_mel(audio: np.ndarray) -> np.ndarray:
    """Compute log-mel spectrogram of shape (T, N_MELS)."""
    _, _, Z = stft(
        audio,
        fs=SAMPLE_RATE,
        window="hann",
        nperseg=WIN_LENGTH,
        noverlap=WIN_LENGTH - HOP_LENGTH,
        nfft=N_FFT,
        boundary="zeros",
        padded=True,
    )
    mag = np.abs(Z).astype(np.float32)
    mel = _MEL_FB @ mag
    log_mel = np.log(np.maximum(mel, 1e-5)).T
    return log_mel.astype(np.float32)


def mel_to_wav(log_mel: np.ndarray, n_iter: int = 32) -> np.ndarray:
    """Invert log-mel spectrogram (T, N_MELS) to mono waveform via Griffin-Lim."""
    mel = np.exp(log_mel.T)
    pinv_fb = np.linalg.pinv(_MEL_FB)
    mag = np.maximum(pinv_fb @ mel, 1e-5)

    rng = np.random.default_rng(0)
    angles = np.exp(2j * np.pi * rng.random(mag.shape))
    spec = mag * angles

    for _ in range(n_iter):
        _, audio = istft(
            spec,
            fs=SAMPLE_RATE,
            window="hann",
            nperseg=WIN_LENGTH,
            noverlap=WIN_LENGTH - HOP_LENGTH,
            nfft=N_FFT,
            input_onesided=True,
        )
        _, _, Z = stft(
            audio,
            fs=SAMPLE_RATE,
            window="hann",
            nperseg=WIN_LENGTH,
            noverlap=WIN_LENGTH - HOP_LENGTH,
            nfft=N_FFT,
            boundary="zeros",
            padded=True,
        )
        # Match frame count
        T = min(Z.shape[1], mag.shape[1])
        phase = Z[:, :T] / np.maximum(np.abs(Z[:, :T]), 1e-8)
        spec = mag[:, :T] * phase

    _, audio = istft(
        spec,
        fs=SAMPLE_RATE,
        window="hann",
        nperseg=WIN_LENGTH,
        noverlap=WIN_LENGTH - HOP_LENGTH,
        nfft=N_FFT,
        input_onesided=True,
    )
    peak = np.max(np.abs(audio))
    if peak > 0:
        audio = 0.95 * audio / peak
    return audio.astype(np.float32)
