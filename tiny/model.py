"""Minimal attention-based text-to-mel model for Svara smoke tests."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from audio import N_MELS


class AdditiveAttention(nn.Module):
    """Bahdanau-style additive attention over encoded text."""

    def __init__(self, d_dec: int, d_enc: int, d_attn: int = 128):
        super().__init__()
        self.w_q = nn.Linear(d_dec, d_attn, bias=False)
        self.w_k = nn.Linear(d_enc, d_attn, bias=False)
        self.v = nn.Linear(d_attn, 1, bias=False)

    def forward(self, query: torch.Tensor, keys: torch.Tensor, mask: torch.Tensor):
        energy = torch.tanh(self.w_q(query).unsqueeze(1) + self.w_k(keys))
        scores = self.v(energy).squeeze(-1)
        scores = scores.masked_fill(~mask, -1e9)
        weights = F.softmax(scores, dim=-1)
        context = torch.bmm(weights.unsqueeze(1), keys).squeeze(1)
        return context, weights


class TinySvaraTTS(nn.Module):
    """Small character + accent conditioned mel-spectrogram TTS model."""

    def __init__(
        self,
        vocab_size: int,
        num_accents: int,
        n_mels: int = N_MELS,
        d_model: int = 192,
        d_dec: int = 256,
    ):
        super().__init__()
        self.n_mels = n_mels
        self.d_model = d_model
        self.d_dec = d_dec

        self.char_emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.accent_emb = nn.Embedding(max(num_accents, 1), d_model)

        self.enc_conv = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Conv1d(d_model, d_model, kernel_size=5, padding=2),
            nn.ReLU(),
        )
        self.enc_gru = nn.GRU(
            d_model, d_model // 2, batch_first=True, bidirectional=True
        )

        self.prenet = nn.Sequential(
            nn.Linear(n_mels, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 128),
            nn.ReLU(),
        )
        self.attn = AdditiveAttention(d_dec, d_model)
        self.dec_gru = nn.GRUCell(128 + d_model, d_dec)
        self.mel_proj = nn.Linear(d_dec + d_model, n_mels)
        self.stop_proj = nn.Linear(d_dec + d_model, 1)

    def encode(self, text_ids: torch.Tensor, accent_ids: torch.Tensor) -> torch.Tensor:
        x = self.char_emb(text_ids).transpose(1, 2)
        x = self.enc_conv(x).transpose(1, 2)
        enc_out, _ = self.enc_gru(x)
        return enc_out + self.accent_emb(accent_ids).unsqueeze(1)

    def _decode_step(
        self,
        prev_mel: torch.Tensor,
        h: torch.Tensor,
        enc_out: torch.Tensor,
        text_mask: torch.Tensor,
    ):
        pre = self.prenet(prev_mel)
        context, _ = self.attn(h, enc_out, text_mask)
        h = self.dec_gru(torch.cat([pre, context], dim=-1), h)
        combined = torch.cat([h, context], dim=-1)
        return self.mel_proj(combined), self.stop_proj(combined).squeeze(-1), h

    def forward(
        self,
        text_ids: torch.Tensor,
        text_lens: torch.Tensor,
        accent_ids: torch.Tensor,
        target_mels: torch.Tensor,
    ):
        B, T_mel, _ = target_mels.shape
        enc_out = self.encode(text_ids, accent_ids)
        text_mask = torch.arange(text_ids.size(1), device=text_ids.device)[None, :] < text_lens[:, None]

        h = torch.zeros(B, self.d_dec, device=text_ids.device)
        prev_mel = torch.zeros(B, self.n_mels, device=text_ids.device)

        mels_out, stops_out = [], []
        for t in range(T_mel):
            mel_t, stop_t, h = self._decode_step(prev_mel, h, enc_out, text_mask)
            mels_out.append(mel_t)
            stops_out.append(stop_t)
            prev_mel = target_mels[:, t]

        return torch.stack(mels_out, dim=1), torch.stack(stops_out, dim=1)

    @torch.no_grad()
    def generate(
        self,
        text_ids: torch.Tensor,
        accent_id: torch.Tensor,
        max_frames: int = 400,
        min_frames: int = 12,
        stop_threshold: float = 0.5,
    ) -> torch.Tensor:
        enc_out = self.encode(text_ids, accent_id)
        text_mask = torch.ones_like(text_ids, dtype=torch.bool)
        h = torch.zeros(1, self.d_dec, device=text_ids.device)
        prev_mel = torch.zeros(1, self.n_mels, device=text_ids.device)

        frames = []
        for step in range(max_frames):
            mel_t, stop_t, h = self._decode_step(prev_mel, h, enc_out, text_mask)
            frames.append(mel_t.squeeze(0))
            prev_mel = mel_t
            if step >= min_frames and torch.sigmoid(stop_t).item() > stop_threshold:
                break

        return torch.stack(frames, dim=0)
