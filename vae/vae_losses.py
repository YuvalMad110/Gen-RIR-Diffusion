"""
The VAE's training loss on x, the RIR at unit energy (`normalise`), and x̂, the decoded waveform, both [B, N]. Every term is
returned per RIR; the loss is

    L = mean(wave) + w_spec · mean(spec) + w_band · mean(band) + β / N · mean(KL)

- wave: α · Σe² / Σx² + (1 − α) · Σ(e² / (D + δ)) / Σ(x² / (D + δ)), e = x − x̂, D the reference's own broadband EDC
  (`normalised_edc`).
- spec: per STFT window n (periodic Hann, hop n/4, centred with zero padding), power averaged over 4 consecutive frames,
  trailing frames dropped, then into one broadband row and ⅓-octave rows (edges 88·2^(k/3) Hz, k = 0…20, rows with no bin
  dropped), each the mean of its bins. Mean |dB| difference with the floor's power per bin, 10^(floor_db / 10) / N · Σw²,
  added to both; averaged over the windows.
- band: un-normalised EDCs (backward-summed energy) of the broadband signal and six octave bands, as a mean |dB| difference
  over the samples where the reference band's EDC lies above band_floor_db of its start; averaged over those samples, then
  over the seven bands. Band signals: an FFT of length 2N times zero-phase raised-cosine masks on log₂ f, flat to
  ±(0.5 − 1/12) octave around the centre, with 1/6-octave flanks.
- KL: ½ Σ (μ² + σ² − 1 − log σ²) over the latent's C · T′ numbers, in nats.

The reference side carries no gradient. STFT windows, pooling matrices and band masks are non-persistent buffers, rebuilt
from the configuration.
"""

import numpy as np
import torch
import torch.nn as nn

from vae.rir_vae import normalised_edc

OCTAVE_CENTRES     = (125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0)  # band EDC, Hz; the broadband row comes first
OCTAVE_FLANK       = 1 / 6                                          # octaves over which a mask falls 1 → 0, centred on ±½
THIRD_OCTAVE_EDGES = 88.0 * 2 ** (np.arange(21) / 3)                # spectrogram rows, Hz
POOLED_FRAMES      = 4                                              # consecutive STFT frames averaged into one
EDC_GUARD          = 1e-12                                          # added to both band EDCs before the log


# =============================================================================
# Representations
# =============================================================================

class PooledSpectrogram(nn.Module):
    """
    Power spectrogram at one window, averaged over POOLED_FRAMES frames and into the broadband and ⅓-octave rows:
    [B, N] → [B, T / POOLED_FRAMES, rows]. `eps` is the silence floor's power per bin.
    """

    def __init__(self, n: int, sr: int, n_fft: int, floor_db: float):
        super().__init__()
        if n_fft % 4:
            raise ValueError(f'spectrogram window {n_fft} is not a multiple of 4; the hop is a quarter window')
        self.n_fft, self.hop = n_fft, n_fft // 4
        if 1 + n // self.hop < POOLED_FRAMES:
            raise ValueError(f'window {n_fft} gives {1 + n // self.hop} frames over {n} samples; pooling needs {POOLED_FRAMES}')
        win = torch.hann_window(n_fft, periodic=True, dtype=torch.float64)
        self.eps = 10 ** (floor_db / 10) / n * float(win.square().sum())

        f = np.fft.rfftfreq(n_fft, 1 / sr)
        thirds = [(f >= a) & (f < b) for a, b in zip(THIRD_OCTAVE_EDGES[:-1], THIRD_OCTAVE_EDGES[1:])]
        rows = np.array([np.ones_like(f)] + [r for r in thirds if r.any()], dtype=np.float64)        # [rows, F]
        self.register_buffer('window', win.float(), persistent=False)
        self.register_buffer('pool', torch.tensor((rows / rows.sum(1, keepdims=True)).T, dtype=torch.float32),
                             persistent=False)                                                      # [F, rows]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        power = torch.stft(x, self.n_fft, self.hop, window=self.window, center=True, pad_mode='constant',
                           return_complex=True).abs().square().transpose(1, 2)                      # [B, T, F]
        t = power.shape[1] // POOLED_FRAMES * POOLED_FRAMES
        return power[:, :t].unflatten(1, (-1, POOLED_FRAMES)).mean(2) @ self.pool                  # [B, T / 4, rows]


class BandEDC(nn.Module):
    """Un-normalised EDCs of the broadband signal and the octave bands at OCTAVE_CENTRES: [B, N] → [B, 7, N]."""

    def __init__(self, n: int, sr: int):
        super().__init__()
        self.n = n
        log_f = np.log2(np.maximum(np.fft.rfftfreq(2 * n, 1 / sr), 1e-3))     # DC kept finite, far below every band
        masks = [np.ones_like(log_f)]
        for fc in OCTAVE_CENTRES:
            ramp = (np.abs(log_f - np.log2(fc)) - 0.5 + OCTAVE_FLANK / 2) / OCTAVE_FLANK  # ≤ 0 on the flat part, ≥ 1 outside
            masks.append(0.5 * (1 + np.cos(np.pi * np.clip(ramp, 0, 1))))
        self.register_buffer('masks', torch.tensor(np.array(masks), dtype=torch.float32), persistent=False)  # [7, N + 1]

    def bands(self, x: torch.Tensor) -> torch.Tensor:
        """The broadband and octave-band signals: [B, N] → [B, 7, N]."""
        return torch.fft.irfft(torch.fft.rfft(x, 2 * self.n)[:, None] * self.masks, n=2 * self.n)[..., :self.n]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bands(x).square().flip(-1).cumsum(-1).flip(-1)                                 # [B, 7, N]


# =============================================================================
# Loss
# =============================================================================

def kl_per_rir(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """KL of N(μ, σ²) from N(0, 1), summed over the latent [B, C, T′]: [B], in nats."""
    return 0.5 * (mu.square() + logvar.exp() - 1 - logvar).sum((1, 2))


class VAELoss(nn.Module):
    """
    The VAE's loss, built from the resolved configuration's `loss` section (`build_loss`, vae/vae_handler.py).

    Args:
        n, sr: waveform length N and sample rate
        alpha: share of the plain part of the waveform term
        delta: δ of the waveform term's EDC weight 1 / (D + δ)
        w_spec, w_band: weights of the spectrogram and band EDC terms; the waveform term's is 1
        spec_windows: STFT window lengths of the spectrogram term, in samples
        floor_db: silence floor in dB of the RIR's energy, added to the spectrogram as power per bin
        band_floor_db: the band EDC term reads each band where its reference EDC lies above this, in dB of its start
        beta: KL weight; the loss adds β / N times the batch mean of KL per RIR
    """

    def __init__(self, n: int, sr: int, alpha: float, delta: float, w_spec: float, w_band: float, spec_windows,
                 floor_db: float, band_floor_db: float, beta: float):
        super().__init__()
        self.n, self.alpha, self.delta, self.beta = n, alpha, delta, beta
        self.weights = {'wave': 1.0, 'spec': w_spec, 'band': w_band}
        self.band_ratio = 10 ** (band_floor_db / 10)
        self.spectrograms = nn.ModuleList([PooledSpectrogram(n, sr, w, floor_db) for w in spec_windows])
        self.band_edc = BandEDC(n, sr)

    @torch.no_grad()
    def reference(self, x: torch.Tensor) -> dict:
        """The target side of every term, from x [B, N] at unit energy."""
        edc_delta = normalised_edc(x) + self.delta                                                 # [B, N]
        edc = self.band_edc(x)                                                                     # [B, 7, N]
        return {'x': x, 'edc_delta': edc_delta, 'energy': (x.square().sum(1), (x.square() / edc_delta).sum(1)),
                'pooled': [s(x) for s in self.spectrograms], 'edc': edc, 'window': edc > edc[..., :1] * self.band_ratio}

    def terms(self, ref: dict, y: torch.Tensor) -> dict:
        """The waveform, spectrogram and band EDC terms of the decoded y [B, N] against `reference`'s output, each [B]."""
        e2 = (ref['x'] - y).square()                                                               # [B, N]
        wave = (self.alpha * e2.sum(1) / ref['energy'][0]
                + (1 - self.alpha) * (e2 / ref['edc_delta']).sum(1) / ref['energy'][1])
        spec = sum((10 * torch.log10((r + s.eps) / (s(y) + s.eps))).abs().mean((1, 2))
                   for r, s in zip(ref['pooled'], self.spectrograms)) / len(self.spectrograms)
        q = (10 * torch.log10((ref['edc'] + EDC_GUARD) / (self.band_edc(y) + EDC_GUARD))).abs()    # [B, 7, N]
        band = ((q * ref['window']).sum(-1) / ref['window'].sum(-1)).mean(1)
        return {'wave': wave, 'spec': spec, 'band': band}

    def reconstruction(self, terms: dict) -> torch.Tensor:
        """The weighted sum of the three reconstruction terms, per RIR [B]: the KL-free quantity validation selects on."""
        return sum(w * terms[k] for k, w in self.weights.items())

    def forward(self, x: torch.Tensor, y: torch.Tensor, mu: torch.Tensor, logvar: torch.Tensor):
        """
        The training objective of one batch.

        Args:
            x: [B, N] the RIR at unit energy, the encoder's input
            y: [B, N] the decoded waveform
            mu, logvar: [B, C, T′] the posterior
        Returns:
            the scalar loss, and each term per RIR ('wave', 'spec', 'band', 'kl'), [B]
        """
        terms = self.terms(self.reference(x), y)
        terms['kl'] = kl_per_rir(mu, logvar)
        return (self.reconstruction(terms) + self.beta / self.n * terms['kl']).mean(), terms
