"""
VAE run settings and lifecycle: the resolved configuration a run records in `vae_config.json`, the checks every
configuration passes before a network is built from it, the precision check every VAE entry point relies on, the run
directories (`outputs/vae/not_completed/<id>/` while training, `outputs/vae/<id>/` once completed), the two content hashes,
and loading a completed VAE.

Holds no defaults: resolve_config receives them (config/vae_model.json and TRAINING_DEFAULTS in run_train_vae.py) with the
swept settings (FLAGS), and loading reads only the run's own vae_config.json. Values derived from the settings are computed,
never set.
"""

import copy
import hashlib
import json
import math
import os
import shutil
import socket
from datetime import datetime
from pathlib import Path

import torch

from utils.io_utils import save_split_identities
from utils.misc import get_git_hash, get_timestamped_logdir
from vae.rir_vae import ENCODER_INPUTS, RIRVAE
from vae.vae_losses import VAELoss

STRIDES    = {16: (2, 2, 4), 32: (2, 4, 4), 64: (2, 4, 8)}  # h → per-stage encoder strides
PRECISIONS = ('fp32', 'tf32')
VAE_ROOT   = Path(__file__).resolve().parents[1] / 'outputs' / 'vae'  # completed runs; runs in training under not_completed/
HASHED     = {                                              # hash → (state-dict prefixes, configuration sections)
    'sha256':         (('encoder.', 'decoder.'), ('signal', 'latent', 'architecture', 'latent_statistics')),
    'encoder_sha256': (('encoder.',),            ('signal', 'latent', 'architecture', 'latent_statistics')),
}

FLAGS = {                                       # swept setting → (section, key)
    'h':              ('latent', 'h'),
    'C':              ('latent', 'C'),
    'beta':           ('loss', 'beta'),
    'encoder_inputs': ('architecture', 'encoder_inputs'),
    'alpha':          ('loss', 'alpha'),
    'w_spec':         ('loss', 'w_spec'),
    'w_band':         ('loss', 'w_band'),
    'epochs':         ('training', 'epochs'),
    'batch_size':     ('training', 'batch_size'),
    'lr':             ('training', 'lr'),
    'precision':      ('training', 'precision'),
}

IMPLEMENTED = {                                 # settings with one implemented value, recorded and checked
    ('signal', 'normalisation'):     'unit_energy',
    ('architecture', 'activation'):  'silu',
    ('architecture', 'norm'):        'weight_norm',
    ('architecture', 'upsampling'):  'nearest',
    ('training', 'optimizer'):       'adamw',
    ('training', 'selection'):       'val_reconstruction',
}


# =============================================================================
# Configuration
# =============================================================================

def resolve_config(defaults: dict, **overrides) -> dict:
    """
    The full configuration of one VAE: the defaults with the swept settings given, plus the derived values (N, strides, T′,
    r, the STFT hop and padding).

    Args:
        defaults:  the sections signal, latent, architecture, loss, training and data; not modified
        overrides: swept settings by FLAGS name; None keeps the default
    Returns:
        the resolved configuration, passed through check_config
    """
    cfg = copy.deepcopy(defaults)
    for name, value in overrides.items():
        if name not in FLAGS:
            raise KeyError(f'{name} is not a swept setting; swept: {", ".join(FLAGS)}')
        if value is not None:
            section, key = FLAGS[name]
            cfg[section][key] = value
    derive(cfg)
    check_config(cfg)
    return cfg


def derive(cfg: dict):
    """Fill in the values that follow from the settings, in place."""
    sig, lat, stft = cfg['signal'], cfg['latent'], cfg['architecture']['stft']
    h = lat['h']
    if h not in STRIDES:
        raise ValueError(f'h {h} has no stride table; available: {sorted(STRIDES)}')
    sig['N']         = int(sig['sr'] * sig['sample_max_sec'])            # as the dataset crops (data/soundspaces.py)
    lat['strides']   = list(STRIDES[h])
    lat['T_prime']   = sig['N'] // h
    lat['r']         = h / lat['C']
    stft['hop']      = h
    stft['pad']      = (stft['n_fft'] - h) // 2


def waveform_branch_frames(n: int, strides) -> int:
    """Output length of the strided convs (kernel 2s, stride s, padding s/2) over n samples."""
    for s in strides:
        n = (n + 2 * (s // 2) - 2 * s) // s + 1
    return n


def check_config(cfg: dict):
    """Raise unless the configuration builds a VAE whose encoder branches and decoder agree on N and T′."""
    sig, lat, arch = cfg['signal'], cfg['latent'], cfg['architecture']
    stft, n, h = arch['stft'], sig['N'], lat['h']

    # ---------- Signal and latent shape ----------
    exact = sig['sr'] * sig['sample_max_sec']
    if abs(exact - n) > 1e-6:
        raise ValueError(f'N = sr · sample_max_sec = {exact} is not a whole number of samples (the dataset crops to {n})')
    if n % h:
        raise ValueError(f'N {n} is not a multiple of h {h}')
    if math.prod(lat['strides']) != h or any(s % 2 for s in lat['strides']):
        raise ValueError(f'strides {lat["strides"]} must be even and multiply to h {h}')
    if lat['T_prime'] != n // h:
        raise ValueError(f'T′ {lat["T_prime"]} is not N / h = {n // h}')

    # ---------- STFT branch framing ----------
    if stft['hop'] != h:
        raise ValueError(f'STFT hop {stft["hop"]} is not h {h}')
    if stft['pad'] < 0 or 2 * stft['pad'] != stft['n_fft'] - h:
        raise ValueError(f'STFT padding {stft["pad"]} is not (n_fft − h) / 2 = {(stft["n_fft"] - h) / 2}')
    frames = {'waveform': waveform_branch_frames(n, lat['strides']),
              'stft':     (n + 2 * stft['pad'] - stft['n_fft']) // stft['hop'] + 1}
    if any(f != n // h for f in frames.values()):
        raise ValueError(f'branch frames {frames} differ from N / h = {n // h}')

    # ---------- Architecture ----------
    if len(arch['widths']) != len(lat['strides']) + 1:
        raise ValueError(f'{len(arch["widths"])} widths for {len(lat["strides"])} stages; expected one more than stages')
    if arch['encoder_inputs'] not in ENCODER_INPUTS:
        raise ValueError(f'encoder inputs {arch["encoder_inputs"]!r} not one of {ENCODER_INPUTS}')
    if arch['encoder_inputs'] == 'wav+comp' and arch['comp_eps'] is None:
        raise ValueError('`wav+comp` needs architecture.comp_eps, which is not set')
    for (section, key), value in IMPLEMENTED.items():
        if cfg[section][key] != value:
            raise ValueError(f'{section}.{key} = {cfg[section][key]!r}; only {value!r} is implemented')

    # ---------- Training ----------
    if cfg['training']['precision'] not in PRECISIONS:
        raise ValueError(f'precision {cfg["training"]["precision"]!r} not one of {PRECISIONS}')


# =============================================================================
# Network and loss
# =============================================================================

def build_vae(cfg: dict) -> RIRVAE:
    """The network a resolved configuration describes, after check_config."""
    check_config(cfg)
    sig, lat, arch = cfg['signal'], cfg['latent'], cfg['architecture']
    return RIRVAE(n=sig['N'], sr=sig['sr'], strides=lat['strides'], C=lat['C'], encoder_inputs=arch['encoder_inputs'],
                  widths=arch['widths'], kernel=arch['kernel'], dilations=arch['dilations'], stft=arch['stft'],
                  f_delta=arch['f_delta'], comp_eps=arch['comp_eps'], logvar_clamp=arch['logvar_clamp'])


def build_loss(cfg: dict) -> VAELoss:
    """The loss a resolved configuration describes: its `loss` section at the signal's N and sample rate."""
    return VAELoss(n=cfg['signal']['N'], sr=cfg['signal']['sr'], **cfg['loss'])


def check_precision(precision: str):
    """
    Raise unless the process runs at `precision`. `fp32` needs NVIDIA_TF32_OVERRIDE=0, which disables TF32 in every cuDNN and
    cuBLAS kernel and must be set before torch is imported; `tf32` needs the variable unset, both of PyTorch's allow_tf32
    flags on, and a GPU of compute capability 8.0 or higher, the first with TF32 (on older GPUs the flags have no effect and
    every kernel runs in fp32).
    """
    if precision not in PRECISIONS:
        raise ValueError(f'precision {precision!r} not one of {PRECISIONS}')
    override = os.environ.get('NVIDIA_TF32_OVERRIDE')
    if precision == 'fp32' and override != '0':
        raise RuntimeError(f'precision fp32 needs NVIDIA_TF32_OVERRIDE=0, set before torch is imported; it is {override!r}')
    flags = {'cuda.matmul': torch.backends.cuda.matmul.allow_tf32, 'cudnn': torch.backends.cudnn.allow_tf32}
    if precision == 'tf32' and (override is not None or not all(flags.values())):
        raise RuntimeError(f'precision tf32 needs NVIDIA_TF32_OVERRIDE unset and both allow_tf32 flags on; '
                           f'NVIDIA_TF32_OVERRIDE is {override!r}, flags {flags}')
    if precision == 'tf32':
        if not torch.cuda.is_available():
            raise RuntimeError('precision tf32 needs a GPU, and none is visible')
        major, minor = torch.cuda.get_device_capability()
        if major < 8:
            raise RuntimeError(f'precision tf32 needs a GPU of compute capability 8.0 or higher; {torch.cuda.get_device_name()} '
                               f'is {major}.{minor}, where TF32 has no effect and the run would train in fp32')


# =============================================================================
# Run directories
# =============================================================================

def run_label(cfg: dict, defaults: dict) -> str:
    """
    A readable name from the swept settings, e.g. `h32_C16_b0_wav+stft_fp32`; a loss weight, batch size or learning rate
    away from its value in `defaults` (the defaults cfg was resolved from) is appended as name and value.
    """
    lat, beta = cfg['latent'], cfg['loss']['beta']
    mantissa, exponent = f'{beta:e}'.split('e')
    parts = [f'h{lat["h"]}', f'C{lat["C"]}', 'b0' if beta == 0 else f'b{float(mantissa):g}e{int(exponent)}',
             cfg['architecture']['encoder_inputs'], cfg['training']['precision']]
    for name in ('alpha', 'w_spec', 'w_band', 'batch_size', 'lr'):
        section, key = FLAGS[name]
        if cfg[section][key] != defaults[section][key]:
            parts.append(f'{name}{cfg[section][key]:g}')
    return '_'.join(parts)


def _session(cfg: dict) -> dict:
    """When, where and from which commit a training session started, and the epoch count it ran under."""
    return {'started': datetime.now().astimezone().isoformat(timespec='seconds'), 'host': socket.gethostname(),
            'git_hash': get_git_hash(), 'epochs': cfg['training']['epochs']}


def write_config(run_dir: Path, cfg: dict):
    """Write cfg to run_dir/vae_config.json, identity first."""
    with open(Path(run_dir) / 'vae_config.json', 'w') as f:
        json.dump({'identity': cfg['identity'], **cfg}, f, indent=2)


def read_config(run_dir: Path) -> dict:
    with open(Path(run_dir) / 'vae_config.json') as f:
        return json.load(f)


def create_run(cfg: dict, label: str, data_record: dict, debug: bool) -> Path:
    """
    Open a new run: name it `vae_<MonDD_HH-MM-SS>_<host>` (`_debug` appended for --debug), add its identity, the data
    section's provenance and an empty latent-statistics section to cfg, create `not_completed/<id>/` and write
    vae_config.json there.

    Args:
        cfg:         resolved configuration (resolve_config); completed in place
        label:       the run's readable name (run_label)
        data_record: the data section's provenance (vae_data.data_record)
        debug:       a --debug run
    Returns:
        the run directory
    """
    run_id  = f'vae_{Path(get_timestamped_logdir()).name}' + ('_debug' if debug else '')
    run_dir = VAE_ROOT / 'not_completed' / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    cfg['identity'] = {'id': run_id, 'label': label, 'sessions': [_session(cfg)], 'completed': None,
                       'sha256': None, 'encoder_sha256': None, 'derived_from': None}
    cfg['data'].update(data_record)
    cfg['latent_statistics'] = None
    write_config(run_dir, cfg)
    return run_dir


def resume_run(vae_id: str, epochs) -> tuple:
    """
    Reopen a run that has not completed, for --resume: its configuration with `epochs` set when given and this session
    recorded, rewritten to its vae_config.json.

    Args:
        vae_id: the run's ID
        epochs: the run's new total, or None to keep its own
    Returns:
        (run directory, configuration)
    """
    run_dir = VAE_ROOT / 'not_completed' / vae_id
    if not run_dir.is_dir():
        done = VAE_ROOT / vae_id
        raise FileNotFoundError(f'no run {vae_id} in training: {run_dir} does not exist'
                                + (f'; it has completed ({done})' if done.is_dir() else ''))
    cfg = read_config(run_dir)
    if epochs is not None:
        cfg['training']['epochs'] = epochs
    cfg['identity']['sessions'].append(_session(cfg))
    write_config(run_dir, cfg)
    return run_dir, cfg


def complete_run(run_dir: Path, cfg: dict, state_dict: dict, latent_statistics: dict, splits) -> Path:
    """
    Complete a trained run, once: record the latent statistics, both content hashes and the completion time in
    vae_config.json, write splits.csv.gz, and move `not_completed/<id>/` to `outputs/vae/<id>/`.

    Args:
        run_dir:           not_completed/<id>/
        cfg:               the run's configuration, its training section holding the selected epoch
        state_dict:        the selected weights, as model.pt holds them
        latent_statistics: μ and σ² statistics over the diffusion split's training set
        splits:            (pool, validation, test) datasets, written as train / eval / test
    Returns:
        the run's final directory
    """
    final = VAE_ROOT / Path(run_dir).name
    if final.exists():
        raise FileExistsError(f'{final} already exists')
    cfg['latent_statistics'] = latent_statistics
    cfg['identity'].update(content_hashes(state_dict, cfg), completed=datetime.now().astimezone().isoformat(timespec='seconds'))
    write_config(run_dir, cfg)
    save_split_identities(run_dir, splits)
    shutil.move(str(run_dir), str(final))
    return final


# =============================================================================
# Hashes and loading
# =============================================================================

def content_hashes(state_dict: dict, cfg: dict) -> dict:
    """
    The run's two content hashes, keyed as HASHED: SHA-256 over the state-dict tensors under the hash's prefixes, in sorted
    key order as fp32 bytes, then the canonical JSON (sorted keys, compact separators) of its configuration sections.
    Raises on a key outside `encoder.` and `decoder.`.
    """
    stray = [k for k in state_dict if not k.startswith(HASHED['sha256'][0])]
    if stray:
        raise ValueError(f'{len(stray)} state-dict key(s) outside encoder. and decoder., e.g. {stray[0]}')
    out = {}
    for name, (prefixes, sections) in HASHED.items():
        digest = hashlib.sha256()
        for key in sorted(k for k in state_dict if k.startswith(prefixes)):
            digest.update(state_dict[key].detach().to('cpu', torch.float32).contiguous().numpy().tobytes())
        digest.update(json.dumps({s: cfg[s] for s in sections}, sort_keys=True, separators=(',', ':')).encode())
        out[name] = digest.hexdigest()
    return out


def load_vae(vae_id: str, device='cpu') -> tuple:
    """
    A completed VAE by ID, from `outputs/vae/<id>/` only, its weights checked against both recorded hashes.

    Args:
        vae_id: the run's ID
        device: where the model goes
    Returns:
        (model in eval mode, its configuration)
    """
    run_dir = VAE_ROOT / vae_id
    if not run_dir.is_dir():
        pending = VAE_ROOT / 'not_completed' / vae_id
        if pending.is_dir():
            raise FileNotFoundError(f'VAE {vae_id} has not completed: it is in {pending} (still training, or stopped)')
        raise FileNotFoundError(f'no VAE {vae_id} in {VAE_ROOT}')
    cfg = read_config(run_dir)
    model = build_vae(cfg)
    model.load_state_dict(torch.load(run_dir / 'model.pt', map_location='cpu', weights_only=True))
    for name, value in content_hashes(model.state_dict(), cfg).items():
        if value != cfg['identity'][name]:
            raise ValueError(f'VAE {vae_id}: {name} of model.pt and vae_config.json is {value}, '
                             f'vae_config.json records {cfg["identity"][name]}')
    return model.to(device).eval(), cfg
