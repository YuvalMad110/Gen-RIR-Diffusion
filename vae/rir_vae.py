"""
The RIR VAE: an encoder from a waveform [B, N] to the posterior's μ and log σ² [B, C, T′], and a decoder from a latent
[B, C, T′] back to the waveform at unit-energy scale, with T′ = N / h.

Frame k of every encoder path is centred on sample k·h + (h − 1)/2: the strided convs (kernel 2s, stride s, zero padding
s/2 per side) and the STFT branch (zero padding (n_fft − h)/2 per side, no centring) frame the waveform identically, and the
decoder's nearest upsampling returns each frame to the samples it came from.

Every weight sits under `encoder.` or `decoder.`, the split the content hashes rely on. The STFT window and mel filters are
non-persistent buffers, rebuilt from the configuration.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import weight_norm
from torchaudio.functional import melscale_fbanks

from utils.acoustic_metrics import ENERGY_FLOOR

ENCODER_INPUTS = ('wav', 'wav+stft', 'wav+comp', 'wav+f')
SMALL_KERNEL   = 3          # residual units of the fusion, the decoder's first stage and the STFT branch; the μ / log σ² head
IO_KERNEL      = 7          # the encoder's input conv, the decoder's latent and output convs


# =============================================================================
# Signal transforms
# =============================================================================

def normalise(x: torch.Tensor) -> torch.Tensor:
    """
    Scale each RIR to unit total energy, Σx² = 1 over all N samples: the encoder's input and the loss's target.

    Args:
        x: [B, N] waveforms
    Returns:
        [B, N] at unit energy; raises if any RIR has zero energy
    """
    energy = x.square().sum(-1, keepdim=True)                                        # [B, 1]
    if (energy == 0).any():
        raise ValueError(f'{int((energy == 0).sum())} RIR(s) have zero energy and cannot be normalised')
    return x / energy.sqrt()


def normalised_edc(x: torch.Tensor) -> torch.Tensor:
    """
    Broadband energy decay curve in linear units: the backward sum of x², floored at ENERGY_FLOOR, divided by its first
    value. The linear form of `compute_edc` (utils/acoustic_metrics.py).

    Args:
        x: [B, N]
    Returns:
        [B, N], 1 at the first sample
    """
    edc = x.square().flip(-1).cumsum(-1).flip(-1).clamp_min(ENERGY_FLOOR)            # [B, N]
    return edc / edc[:, :1]


# =============================================================================
# Building blocks
# =============================================================================

def wn_conv(c_in: int, c_out: int, kernel: int, **kwargs) -> nn.Conv1d:
    """A weight-normalised 1D convolution."""
    return weight_norm(nn.Conv1d(c_in, c_out, kernel, **kwargs))


class ResidualUnit(nn.Module):
    """x + conv1×1(SiLU(conv_k,d(SiLU(x)))) at a fixed width; zero 'same' padding keeps the length."""

    def __init__(self, width: int, kernel: int, dilation: int = 1):
        super().__init__()
        self.conv = wn_conv(width, width, kernel, dilation=dilation, padding=dilation * (kernel - 1) // 2)
        self.mix  = wn_conv(width, width, 1)

    def forward(self, x):
        return x + self.mix(F.silu(self.conv(F.silu(x))))


class EncoderStage(nn.Sequential):
    """Residual units at the input width (one per dilation), then a strided conv: kernel 2s, stride s, zero padding s/2
    per side, so L samples become L/s frames and frame k is centred on input sample k·s + (s − 1)/2."""

    def __init__(self, c_in: int, c_out: int, stride: int, kernel: int, dilations):
        units = [ResidualUnit(c_in, kernel, d) for d in dilations]
        super().__init__(*units, nn.SiLU(), wn_conv(c_in, c_out, 2 * stride, stride=stride, padding=stride // 2))


class DecoderStage(nn.Sequential):
    """Nearest-neighbour upsampling ×s and a conv of kernel 2s + 1 with zero 'same' padding, then residual units at the
    output width (one per dilation)."""

    def __init__(self, c_in: int, c_out: int, stride: int, kernel: int, dilations):
        upsample = [nn.SiLU(), nn.Upsample(scale_factor=stride, mode='nearest'), wn_conv(c_in, c_out, 2 * stride + 1, padding=stride)]
        super().__init__(*upsample, *[ResidualUnit(c_out, kernel, d) for d in dilations])


# =============================================================================
# Encoder branches
# =============================================================================

class WaveformBranch(nn.Sequential):
    """Input conv to widths[0], then one EncoderStage per stride: [B, channels, N] → [B, widths[-1], N / Π strides]."""

    def __init__(self, channels: int, widths, strides, kernel: int, dilations):
        stages = [EncoderStage(widths[i], widths[i + 1], s, kernel, dilations) for i, s in enumerate(strides)]
        super().__init__(wn_conv(channels, widths[0], IO_KERNEL, padding=IO_KERNEL // 2), *stages)


class StftBranch(nn.Module):
    """
    Log mel-band power at the latent frame rate, then a 1×1 conv and kernel-3 residual units: [B, N] → [B, width, N / hop].

    The waveform is zero-padded by `pad` per side and framed with no centring. Each mel filter is normalised to sum 1, so a
    band is the mean power over its bins. The input is 10·log10((band + ε) / ε) / 20 with ε the floor's power per bin,
    10^(floor_db / 10) / N · Σw²: 0 at the floor.
    """

    def __init__(self, n: int, sr: int, n_fft: int, hop: int, pad: int, window: str, n_mels: int, f_min: float,
                 f_max: float, mel_scale: str, floor_db: float, width: int, units: int):
        super().__init__()
        self.n_fft, self.hop, self.pad = n_fft, hop, pad
        win = getattr(torch, f'{window}_window')(n_fft, periodic=True, dtype=torch.float32)
        bands = melscale_fbanks(n_fft // 2 + 1, f_min, f_max, n_mels, sr, mel_scale=mel_scale)     # [F, M]
        if (bands.sum(0) == 0).any():
            raise ValueError(f'{int((bands.sum(0) == 0).sum())} of {n_mels} mel filters cover no bin at n_fft {n_fft}')
        self.register_buffer('window', win, persistent=False)
        self.register_buffer('bands', bands / bands.sum(0, keepdim=True), persistent=False)
        self.eps   = 10 ** (floor_db / 10) / n * float(win.square().sum())
        self.proj  = wn_conv(n_mels, width, 1)
        self.units = nn.Sequential(*[ResidualUnit(width, SMALL_KERNEL) for _ in range(units)])

    def log_bands(self, x: torch.Tensor) -> torch.Tensor:
        """[B, N] → [B, M, N / hop] band power in dB above the floor, ÷ 20."""
        frames = torch.stft(F.pad(x, (self.pad, self.pad)), self.n_fft, self.hop, window=self.window,
                            center=False, return_complex=True)                             # [B, F, T′]
        band = torch.einsum('bft,fm->bmt', frames.abs().square(), self.bands)               # [B, M, T′]
        return 10 * torch.log10((band + self.eps) / self.eps) / 20

    def forward(self, x):
        return self.units(self.proj(self.log_bands(x)))


# =============================================================================
# Encoder, decoder, VAE
# =============================================================================

class Encoder(nn.Module):
    """
    Waveform branch (with STFT branch for `wav+stft`), fused at the latent frame rate: concat → 1×1 conv to the top width →
    kernel-3 residual unit → kernel-3 conv to 2C, split into μ and log σ² (clamped). `wav+comp` and `wav+f` add a second
    channel to the waveform branch: the companded copy sign(x)·log(1 + |x|/comp_eps), or the EDC-flattened copy
    x / √(D + f_delta) with D the input's own normalised EDC.
    """

    def __init__(self, n: int, sr: int, strides, C: int, encoder_inputs: str, widths, kernel: int, dilations,
                 stft: dict, f_delta: float, comp_eps, logvar_clamp):
        super().__init__()
        self.inputs, self.f_delta, self.comp_eps, self.logvar_clamp = encoder_inputs, f_delta, comp_eps, tuple(logvar_clamp)
        channels = 2 if encoder_inputs in ('wav+comp', 'wav+f') else 1
        self.waveform = WaveformBranch(channels, widths, strides, kernel, dilations)
        self.stft = StftBranch(n, sr, **stft) if encoder_inputs == 'wav+stft' else None
        merged = widths[-1] + (stft['width'] if self.stft is not None else 0)
        self.merge = wn_conv(merged, widths[-1], 1)
        self.unit  = ResidualUnit(widths[-1], SMALL_KERNEL)
        self.head  = wn_conv(widths[-1], 2 * C, SMALL_KERNEL, padding=SMALL_KERNEL // 2)

    def waveform_channels(self, x: torch.Tensor) -> torch.Tensor:
        """[B, N] → [B, 1 or 2, N]: x, and the second channel its encoder input names."""
        if self.inputs == 'wav+comp':
            return torch.stack([x, x.sign() * torch.log1p(x.abs() / self.comp_eps)], 1)
        if self.inputs == 'wav+f':
            return torch.stack([x, x / (normalised_edc(x) + self.f_delta).sqrt()], 1)
        return x[:, None]

    def branches(self, x: torch.Tensor) -> list:
        """Each branch's output at the merge input, [B, width_i, T′]."""
        out = [self.waveform(self.waveform_channels(x))]
        if self.stft is not None:
            out.append(self.stft(x))
        return out

    def forward(self, x: torch.Tensor):
        merged = self.unit(self.merge(F.silu(torch.cat(self.branches(x), 1))))             # [B, widths[-1], T′]
        mu, logvar = self.head(F.silu(merged)).chunk(2, 1)                                  # [B, C, T′] each
        return mu, logvar.clamp(*self.logvar_clamp)


class Decoder(nn.Sequential):
    """Kernel-7 conv to the top width → kernel-3 residual unit → the encoder's stages in reverse → kernel-7 conv to one
    channel, no bias: [B, C, T′] → [B, 1, N]."""

    def __init__(self, strides, C: int, widths, kernel: int, dilations):
        stages = [DecoderStage(widths[i + 1], widths[i], s, kernel, dilations) for i, s in reversed(list(enumerate(strides)))]
        super().__init__(wn_conv(C, widths[-1], IO_KERNEL, padding=IO_KERNEL // 2), ResidualUnit(widths[-1], SMALL_KERNEL),
                         *stages, nn.SiLU(), wn_conv(widths[0], 1, IO_KERNEL, padding=IO_KERNEL // 2, bias=False))


class RIRVAE(nn.Module):
    """
    The VAE's API: `encode` a waveform [B, N] to μ, log σ² [B, C, T′], normalising it to unit energy inside; `decode` a
    latent [B, C, T′] to a waveform [B, N] at unit-energy scale.

    Args:
        n: waveform length N, a multiple of Π strides
        strides: the encoder's per-stage strides, product h
        C: latent channels
        encoder_inputs: one of ENCODER_INPUTS
        widths: stage widths, len(strides) + 1, from the input conv to the top
        kernel, dilations: the stages' residual units
        stft: StftBranch settings, used by `wav+stft`
        f_delta: δ of the EDC-flattened copy (`wav+f`)
        comp_eps: ε of the companded copy (`wav+comp`)
        logvar_clamp: [min, max] of log σ²
    """

    def __init__(self, n: int, sr: int, strides, C: int, encoder_inputs: str, widths, kernel: int, dilations,
                 stft: dict, f_delta: float, comp_eps, logvar_clamp):
        super().__init__()
        self.n = n
        self.encoder = Encoder(n, sr, strides, C, encoder_inputs, widths, kernel, dilations, stft, f_delta, comp_eps,
                               logvar_clamp)
        self.decoder = Decoder(strides, C, widths, kernel, dilations)

    def encode(self, rir: torch.Tensor):
        """[B, N] → μ, log σ² [B, C, T′], from the RIR at unit energy."""
        if rir.shape[-1] != self.n:
            raise ValueError(f'expected {self.n} samples, got {rir.shape[-1]}')
        return self.encoder(normalise(rir))

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """[B, C, T′] → [B, N] at unit-energy scale."""
        return self.decoder(z)[:, 0]
