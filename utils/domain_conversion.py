"""
Conversion between an RIR waveform and the signal the diffusion model runs on.

One converter class per rir_domain; all conversion between the two goes through it. It is built from the run's
signal settings, each required: rir_domain from run_config['model_config'] and sr_target, sample_max_sec from
run_config['args'], plus the domain's own: rir_gain, scale_rir, scale_exponent (and n_fft, hop_length) for waveform and
spectrogram; for latent the run's VAE, which the caller loads and passes, and latent_min_std.

    domain_converter = DomainConverter.from_run_config(run_config)                   # latent: autoencoder=(vae, vae_config)
    x   = domain_converter.waveform_to_model(batch['rir'], rt60=batch.get('rt60'))   # [B, N] -> [B, C, H, W]
    rir = domain_converter.model_to_waveform(generated, rt60=batch.get('rt60'))      # [B, C, H, W] -> [B, N]
"""

import torch

from utils.signal_proc import scale_rir, spectrogram_to_waveform, unscale_rir, waveform_to_spectrogram


class DomainConverter:
    """
    Waveform <-> model signal for one run.

    Subclasses set `shape` (C, H, W), `positions_per_second` (positions per second along the last axis) and `unscaling`
    (recorded in each generation set's config), and implement _to_model / _from_model.
    """

    def __init__(self, *, sr: int, n_samples: int):
        self.sr = sr
        self.n_samples = n_samples

    # ---------- Construction ----------
    @classmethod
    def from_run_config(cls, run_config: dict, autoencoder=None) -> 'DomainConverter':
        """
        Build the converter a run was trained with, from its loaded run_config.json. Every setting is required.

        Args:
            run_config:  The run's run_config.json
            autoencoder: (VAE model, its vae_config) for a latent run, as load_vae returns them; None otherwise

        Raises:
            ValueError on a run that records no rir_domain (it predates the converter and is not supported), on a latent
            run without its autoencoder or with one whose sha256 differs from the run's record, and on an autoencoder
            passed to a run of another domain.
        """
        model_config, args = run_config['model_config'], run_config['args']
        if 'rir_domain' not in model_config:
            raise ValueError("run_config['model_config'] records no 'rir_domain': the run predates the domain "
                             'converter and is not supported.')
        rir_domain = model_config['rir_domain']
        if rir_domain not in CONVERTERS:
            raise ValueError(f"Unknown rir_domain '{rir_domain}'; expected one of {sorted(CONVERTERS)}")
        if (rir_domain == 'latent') != (autoencoder is not None):
            raise ValueError(f"rir_domain '{rir_domain}' with autoencoder {'given' if autoencoder else 'None'}: a latent "
                             f"run needs its VAE, and only a latent run takes one")

        if args['sample_max_sec'] is None:
            raise ValueError('sample_max_sec is None: the converter needs a fixed RIR length.')
        common = dict(sr=args['sr_target'], n_samples=int(args['sr_target'] * args['sample_max_sec']))   # the dataset's crop

        if rir_domain == 'latent':
            vae, vae_config = autoencoder
            recorded = run_config['autoencoder']['sha256']
            if vae_config['identity']['sha256'] != recorded:
                raise ValueError(f"VAE {vae_config['identity']['id']} has sha256 {vae_config['identity']['sha256']}; "
                                 f"the run was trained with {recorded}")
            if model_config.get('latent_min_std') is None:
                raise ValueError("a latent run records latent_min_std in run_config['model_config']")
            return LatentConverter(vae=vae, vae_config=vae_config, latent_min_std=model_config['latent_min_std'], **common)

        common.update(rir_gain=model_config['rir_gain'], scale_rir=args['scale_rir'], scale_exponent=args['scale_exponent'])
        if rir_domain == 'spectrogram':
            return SpectrogramConverter(n_fft=args['n_fft'], hop_length=args['hop_length'], **common)
        return CONVERTERS[rir_domain](**common)

    # ---------- Conversion ----------
    def waveform_to_model(self, rir: torch.Tensor, rt60=None) -> torch.Tensor:
        """
        Args:
            rir:  Natural waveforms [B, N]
            rt60: Reverberation time per RIR [B]; required when the run scales, ignored otherwise

        Returns:
            The model signal [B, C, H, W], on rir's device.
        """
        if rir.dim() != 2 or rir.shape[1] != self.n_samples:
            raise ValueError(f'expected waveforms [B, {self.n_samples}], got {tuple(rir.shape)}')
        return self._to_model(rir.float(), rt60)

    def model_to_waveform(self, x: torch.Tensor, rt60=None) -> torch.Tensor:
        """
        Args:
            x:    Model signal [B, C, H, W]
            rt60: Reverberation time per RIR [B]; required when the run scales, ignored otherwise

        Returns:
            Natural waveforms [B, N], on x's device. Gradients pass through.
        """
        if x.dim() != 4 or tuple(x.shape[1:]) != self.shape:
            raise ValueError(f'expected model signal [B, {", ".join(map(str, self.shape))}], got {tuple(x.shape)}')
        return self._from_model(x.float(), rt60)

    # ---------- Checks ----------
    def check_model(self, model) -> None:
        """Raise unless the model's in_channels, out_channels and sample_size match this converter's shape."""
        expected = {'in_channels': self.shape[0], 'out_channels': self.shape[0], 'sample_size': self.shape[1:]}
        found = {'in_channels': model.config['in_channels'], 'out_channels': model.config['out_channels'],
                 'sample_size': tuple(int(s) for s in model.sample_size)}
        if found != expected:
            raise ValueError(f'the model does not match the converter: model {found}, converter {expected}')

    # ---------- Domain mapping, per subclass ----------
    def _to_model(self, rir: torch.Tensor, rt60) -> torch.Tensor:
        raise NotImplementedError

    def _from_model(self, x: torch.Tensor, rt60) -> torch.Tensor:
        raise NotImplementedError


# =============================================================================
# Waveform and spectrogram: decay flattening and a constant gain
# =============================================================================

class ScaledConverter(DomainConverter):
    """
    Flattens each RIR's decay at the rate its rt60 implies (when the run scales), multiplies by rir_gain, and maps to the
    domain's tensor; model_to_waveform undoes the three in reverse.

    Subclasses implement _map_to / _map_from, the domain mapping alone.
    """

    def __init__(self, *, rir_gain: float, scale_rir: bool, scale_exponent: float, **common):
        super().__init__(**common)
        if not rir_gain > 0:
            raise ValueError(f'rir_gain must be positive, got {rir_gain}')
        if not scale_exponent > 0:
            raise ValueError(f'scale_exponent must be positive, got {scale_exponent}')
        self.rir_gain = rir_gain
        self.scale_rir = scale_rir
        self.scale_exponent = scale_exponent
        self.unscaling = 'condition_rt60' if scale_rir else 'none'

    def _to_model(self, rir, rt60):
        if self.scale_rir:
            rir = scale_rir(rir, self.sr, self._checked_rt60(rt60, rir.shape[0]), self.scale_exponent)
        return self._map_to(rir * self.rir_gain)

    def _from_model(self, x, rt60):
        rir = self._map_from(x) / self.rir_gain                                 # [B, N]
        if self.scale_rir:
            rir = unscale_rir(rir, self.sr, self._checked_rt60(rt60, rir.shape[0]), self.scale_exponent)
        return rir

    def _checked_rt60(self, rt60, batch_size: int) -> torch.Tensor:
        if rt60 is None:
            raise ValueError('this run scales its RIRs by rt60, but no rt60 was given')
        if not torch.is_tensor(rt60) or tuple(rt60.shape) != (batch_size,):
            raise ValueError(f'expected rt60 as a tensor [{batch_size}], got {getattr(rt60, "shape", type(rt60))}')
        return rt60

    def _map_to(self, rir: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def _map_from(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class WaveformConverter(ScaledConverter):
    """The RIR as a 1 x N image: one real channel, a height-1 axis the 2D UNet leaves untouched."""

    def __init__(self, **common):
        super().__init__(**common)
        self.shape = (1, 1, self.n_samples)
        self.positions_per_second = self.sr

    def _map_to(self, rir):
        return rir[:, None, None, :]                    # [B, 1, 1, N]

    def _map_from(self, x):
        return x.reshape(x.shape[0], -1)                # [B, N]


class SpectrogramConverter(ScaledConverter):
    """The RIR's STFT, real and imaginary parts as two channels."""

    def __init__(self, *, n_fft: int, hop_length: int, **common):
        super().__init__(**common)
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.shape = (2, n_fft // 2 + 1, self.n_samples // hop_length + 1)
        self.positions_per_second = self.sr / hop_length

    def _map_to(self, rir):
        return waveform_to_spectrogram(rir, self.hop_length, self.n_fft)          # [B, 2, F, frames]

    def _map_from(self, x):
        return spectrogram_to_waveform(x, self.hop_length, self.n_fft, length=self.n_samples)   # [B, N]


# =============================================================================
# Latent: the VAE's posterior mean, normalised per channel
# =============================================================================

class LatentConverter(DomainConverter):
    """
    The VAE's posterior mean μ [C, T′] as a C x 1 x T′ image, normalised per channel:

        z_c = (μ_c - m_c) / s_c,    s_c = std(μ_c) if std(μ_c) >= latent_min_std, else 1

    with m_c and std(μ_c) from the VAE config's latent_statistics. model_to_waveform inverts it and decodes, so the
    waveform comes out at unit energy: no rir_gain, no decay scaling, rt60 ignored.

    The VAE runs on its own device, and each result returns on its input's device. Neither direction holds no_grad or
    sets a precision: callers hold no_grad, and the process's precision applies.
    """

    def __init__(self, *, vae, vae_config: dict, latent_min_std: float, **common):
        super().__init__(**common)
        check_vae_signal(vae_config, self.sr, self.n_samples)
        latent, statistics = vae_config['latent'], vae_config['latent_statistics']
        self.vae = vae
        self.unscaling = 'none'
        self.shape = (latent['C'], 1, latent['T_prime'])
        self.positions_per_second = self.sr / latent['h']

        std = torch.tensor(statistics['mu_std'], dtype=torch.float32)                    # [C]
        self.mu_mean = torch.tensor(statistics['mu_mean'], dtype=torch.float32)[:, None]  # [C, 1]
        self.mu_scale = torch.where(std >= latent_min_std, std, torch.ones_like(std))[:, None]   # [C, 1]

    def _vae_device(self) -> torch.device:
        return next(self.vae.parameters()).device

    def _to_model(self, rir, rt60):
        device = self._vae_device()
        mu, _ = self.vae.encode(rir.to(device))                                              # [B, C, T′]
        z = (mu - self.mu_mean.to(device)) / self.mu_scale.to(device)
        return z[:, :, None, :].to(rir.device)                                               # [B, C, 1, T′]

    def _from_model(self, x, rt60):
        device = self._vae_device()
        mu = x[:, :, 0, :].to(device) * self.mu_scale.to(device) + self.mu_mean.to(device)  # [B, C, T′]
        return self.vae.decode(mu).to(x.device)                                              # [B, N]


def check_vae_signal(vae_config: dict, sr: int, n_samples: int) -> None:
    """Raise unless the VAE of `vae_config` was trained at sample rate `sr` on RIRs of `n_samples` samples."""
    signal = vae_config['signal']
    if (signal['sr'], signal['N']) != (sr, n_samples):
        raise ValueError(f"VAE {vae_config['identity']['id']} runs at sr {signal['sr']}, N {signal['N']}; the run at "
                         f"sr {sr}, N {n_samples}")


CONVERTERS = {'waveform': WaveformConverter, 'spectrogram': SpectrogramConverter, 'latent': LatentConverter}
