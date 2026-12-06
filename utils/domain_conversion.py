"""
Conversion between an RIR waveform and the signal the diffusion model runs on.

One converter class per rir_domain; all conversion between the two goes through it. It is built from the run's
signal settings, each required: rir_domain and rir_gain from run_config['model_config']; sr_target, sample_max_sec,
n_fft, hop_length, scale_rir and scale_exponent from run_config['args'].

    domain_converter = DomainConverter.from_run_config(run_config)
    x   = domain_converter.waveform_to_model(batch['rir'], rt60=batch.get('rt60'))   # [B, N] -> [B, C, H, W]
    rir = domain_converter.model_to_waveform(generated, rt60=batch.get('rt60'))      # [B, C, H, W] -> [B, N]
"""

import torch

from utils.signal_proc import scale_rir, spectrogram_to_waveform, unscale_rir, waveform_to_spectrogram


class DomainConverter:
    """
    Waveform <-> model signal for one run: flattens each RIR's decay at the rate its rt60 implies (when the
    run scales), multiplies by rir_gain, and maps to the domain's tensor; model_to_waveform undoes the three in reverse.

    Subclasses set `shape` (C, H, W) and `positions_per_second` (positions per second along the last axis), and
    implement _to_model / _from_model.
    """

    def __init__(self, *, rir_gain: float, sr: int, n_samples: int, scale_rir: bool, scale_exponent: float):
        if not rir_gain > 0:
            raise ValueError(f'rir_gain must be positive, got {rir_gain}')
        if not scale_exponent > 0:
            raise ValueError(f'scale_exponent must be positive, got {scale_exponent}')
        self.rir_gain = rir_gain
        self.sr = sr
        self.n_samples = n_samples
        self.scale_rir = scale_rir
        self.scale_exponent = scale_exponent
        # Recorded in each generation set's config
        self.unscaling = 'condition_rt60' if scale_rir else 'none'

    # ---------- Construction ----------
    @classmethod
    def from_run_config(cls, run_config: dict) -> 'DomainConverter':
        """
        Build the converter a run was trained with, from its loaded run_config.json. Every setting is required.

        Raises:
            ValueError on a run that records no rir_domain: it predates the converter and is not supported.
        """
        model_config, args = run_config['model_config'], run_config['args']
        if 'rir_domain' not in model_config:
            raise ValueError("run_config['model_config'] records no 'rir_domain': the run predates the domain "
                             'converter and is not supported.')
        rir_domain = model_config['rir_domain']
        if rir_domain not in CONVERTERS:
            raise ValueError(f"Unknown rir_domain '{rir_domain}'; expected one of {sorted(CONVERTERS)}")

        if args['sample_max_sec'] is None:
            raise ValueError('sample_max_sec is None: the converter needs a fixed RIR length.')
        common = dict(rir_gain=model_config['rir_gain'], sr=args['sr_target'],
                      n_samples=int(args['sr_target'] * args['sample_max_sec']),   # the dataset's crop length
                      scale_rir=args['scale_rir'], scale_exponent=args['scale_exponent'])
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
        rir = rir.float()
        if self.scale_rir:
            rir = scale_rir(rir, self.sr, self._checked_rt60(rt60, rir.shape[0]), self.scale_exponent)
        return self._to_model(rir * self.rir_gain)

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
        rir = self._from_model(x.float()) / self.rir_gain                       # [B, N]
        if self.scale_rir:
            rir = unscale_rir(rir, self.sr, self._checked_rt60(rt60, rir.shape[0]), self.scale_exponent)
        return rir

    # ---------- Checks ----------
    def check_model(self, model) -> None:
        """Raise unless the model's in_channels, out_channels and sample_size match this converter's shape."""
        expected = {'in_channels': self.shape[0], 'out_channels': self.shape[0], 'sample_size': self.shape[1:]}
        found = {'in_channels': model.config['in_channels'], 'out_channels': model.config['out_channels'],
                 'sample_size': tuple(int(s) for s in model.sample_size)}
        if found != expected:
            raise ValueError(f'the model does not match the converter: model {found}, converter {expected}')

    def _checked_rt60(self, rt60, batch_size: int) -> torch.Tensor:
        if rt60 is None:
            raise ValueError('this run scales its RIRs by rt60, but no rt60 was given')
        if not torch.is_tensor(rt60) or tuple(rt60.shape) != (batch_size,):
            raise ValueError(f'expected rt60 as a tensor [{batch_size}], got {getattr(rt60, "shape", type(rt60))}')
        return rt60

    # ---------- Domain mapping, per subclass ----------
    def _to_model(self, rir: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def _from_model(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class WaveformConverter(DomainConverter):
    """The RIR as a 1 x N image: one real channel, a height-1 axis the 2D UNet leaves untouched."""

    def __init__(self, **common):
        super().__init__(**common)
        self.shape = (1, 1, self.n_samples)
        self.positions_per_second = self.sr

    def _to_model(self, rir):
        return rir[:, None, None, :]                    # [B, 1, 1, N]

    def _from_model(self, x):
        return x.reshape(x.shape[0], -1)                # [B, N]


class SpectrogramConverter(DomainConverter):
    """The RIR's STFT, real and imaginary parts as two channels."""

    def __init__(self, *, n_fft: int, hop_length: int, **common):
        super().__init__(**common)
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.shape = (2, n_fft // 2 + 1, self.n_samples // hop_length + 1)
        self.positions_per_second = self.sr / hop_length

    def _to_model(self, rir):
        return waveform_to_spectrogram(rir, self.hop_length, self.n_fft)          # [B, 2, F, frames]

    def _from_model(self, x):
        return spectrogram_to_waveform(x, self.hop_length, self.n_fft, length=self.n_samples)   # [B, N]


CONVERTERS = {'waveform': WaveformConverter, 'spectrogram': SpectrogramConverter}
