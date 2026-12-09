"""
VAE run settings and lifecycle: the resolved configuration a run records in `vae_config.json`, the checks every
configuration passes before a network is built from it, the precision check every VAE entry point relies on, the run
directories (`outputs/vae/not_completed/<id>/` while training, `outputs/vae/<id>/` once completed), a new run continuing a
completed one from the state before its decay (--extend), the two content hashes, and loading a completed VAE, from its
own run directory or from a diffusion run's copy.

Holds no defaults: resolve_config receives them (config/vae_model.json and TRAINING_DEFAULTS in run_train_vae.py) with the
swept settings (FLAGS), and loading reads only the run's own vae_config.json. Values derived from the settings are computed,
never set.
"""

import copy
import csv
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

COMPLETION_KEYS = ('selected_epoch', 'selected_val_rec', 'last_epoch', 'steps_per_epoch', 'decay_start_epoch')  # training, at completion
EXTENSION_START = ('checkpoint_decay_start.pt', 'history.csv', 'first_steps.csv', 'grad_shares.csv', 'train.log')  # a parent's files --extend reads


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


def decay_start_epoch(train_cfg: dict):
    """The first epoch of the linear decay, ⌊(1 − decay_share) · epochs⌋; None while the run is open-ended."""
    if train_cfg['epochs'] is None:
        return None
    return math.floor((1 - train_cfg['decay_share']) * train_cfg['epochs'] + 1e-9)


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


def create_run(cfg: dict, label: str, data_record: dict, debug: bool, derived_from: str = None) -> Path:
    """
    Open a new run: name it `vae_<MonDD_HH-MM-SS>_<host>` (`_debug` appended for --debug), add its identity, the data
    section's provenance and an empty latent-statistics section to cfg, create `not_completed/<id>/` and write
    vae_config.json there.

    Args:
        cfg:          resolved configuration (resolve_config or extension_config); completed in place
        label:        the run's readable name (run_label)
        data_record:  the data section's provenance (vae_data.data_record)
        debug:        a --debug run, or the extension of one
        derived_from: the ID of the run this one continues (--extend); None for a run from scratch
    Returns:
        the run directory
    """
    run_id  = f'vae_{Path(get_timestamped_logdir()).name}' + ('_debug' if debug else '')
    run_dir = VAE_ROOT / 'not_completed' / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    cfg['identity'] = {'id': run_id, 'label': label, 'sessions': [_session(cfg)], 'completed': None,
                       'sha256': None, 'encoder_sha256': None, 'derived_from': derived_from}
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


# =============================================================================
# Extension: a new run continuing a completed one from the state before its decay
# =============================================================================

def extension_config(parent_id: str, epochs: int) -> dict:
    """
    The configuration of a new run that continues the completed run `parent_id` from its checkpoint_decay_start.pt
    (--extend): the parent's settings with `epochs` as the total, without the values a run records at completion, and the
    parent's identity as `parent_identity` (an earlier ancestor's as `parent_parent_identity`, and so on). Raises before
    anything is written unless the parent has completed with every file in EXTENSION_START, and unless the new total's decay
    starts after the checkpoint's epoch.

    Args:
        parent_id: the completed run's ID
        epochs:    the new run's total
    Returns:
        the configuration, which create_extension gives its identity
    """
    parent_dir = VAE_ROOT / parent_id
    if not (parent_dir / 'vae_config.json').is_file():
        raise FileNotFoundError(f'no completed VAE {parent_id} to extend: {parent_dir / "vae_config.json"} does not exist')
    missing = [name for name in EXTENSION_START if not (parent_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f'{parent_dir} lacks {", ".join(missing)}')

    # ---------- The parent's settings, its identities kept apart ----------
    parent = read_config(parent_dir)
    ancestry = {f'parent_{key}': parent.pop(key) for key in [k for k in parent if k.endswith('identity')]}
    cfg = {**ancestry, **parent}
    first = cfg['training']['decay_start_epoch']                 # the epoch after the checkpoint's: the extension's first
    for key in COMPLETION_KEYS:
        del cfg['training'][key]
    cfg['training']['epochs'] = epochs
    cfg['latent_statistics'] = None

    # ---------- The decay starts after the checkpoint ----------
    decay_from = decay_start_epoch(cfg['training'])
    if decay_from < first:
        lowest = math.ceil(first / (1 - cfg['training']['decay_share']))
        raise ValueError(f'with epochs {epochs} the decay starts at epoch {decay_from}, at or before epoch {first - 1} of '
                         f'{parent_id}\'s checkpoint_decay_start.pt; the lowest total that starts it after is {lowest}')
    return cfg


def create_extension(parent_id: str, cfg: dict, label: str, data_record: dict) -> Path:
    """
    Open the run extension_config prepared as a new run derived from its parent (create_run), and start it from the
    parent's checkpoint_decay_start.pt: that state as checkpoint_last.pt for VAETrainer.resume, the selection starting at
    its epoch; its weights as model.pt; the parent's history.csv, first_steps.csv and grad_shares.csv up to that epoch; and
    the parent's train.log as parent_train.log (an ancestor's parent_train.log as parent_parent_train.log, and so on). Raises
    before anything is written unless the run's data matches the parent's, so the per-epoch draws continue the parent's.
    The parent is only read.

    Args:
        parent_id:   the completed run's ID
        cfg:         extension_config's configuration; completed in place
        label:       the run's readable name (run_label)
        data_record: the data section's provenance (vae_data.data_record)
    Returns:
        the run directory
    """
    parent_dir = VAE_ROOT / parent_id
    parent = read_config(parent_dir)

    # ---------- Same data as the parent ----------
    differ = [k for k in ('filters', 'draw', 'counts') if data_record[k] != parent['data'][k]]
    if data_record['mapping_csv']['md5'] != parent['data']['mapping_csv']['md5']:
        differ.append('mapping_csv md5')
    if differ:
        raise ValueError(f'the data differs from {parent_id}\'s in {", ".join(differ)}; its per-epoch draws would not continue')

    # ---------- The parent's state before its decay ----------
    ckpt = torch.load(parent_dir / 'checkpoint_decay_start.pt', map_location='cpu', weights_only=True)
    epoch, history = ckpt['epoch'], ckpt['history']
    if epoch < 0 or epoch != parent['training']['decay_start_epoch'] - 1 or [r['epoch'] for r in history] != list(range(epoch + 1)):
        raise ValueError(f'{parent_id}\'s checkpoint_decay_start.pt holds epoch {epoch} and {len(history)} history rows; its '
                         f'decay starts at epoch {parent["training"]["decay_start_epoch"]}')

    # ---------- The new run, started from that state ----------
    run_dir = create_run(cfg, label, data_record, debug=cfg['training']['debug_batches'] is not None, derived_from=parent_id)
    best = {'epoch': epoch, 'val_rec': history[-1]['val_rec']}
    torch.save({**ckpt, 'epochs': cfg['training']['epochs'], 'best': best}, run_dir / 'checkpoint_last.pt')
    torch.save(ckpt['model'], run_dir / 'model.pt')
    steps = (epoch + 1) * parent['training']['steps_per_epoch']
    _copy_rows(parent_dir / 'history.csv', run_dir / 'history.csv', lambda row: int(row['epoch']) <= epoch)
    _copy_rows(parent_dir / 'first_steps.csv', run_dir / 'first_steps.csv', lambda row: int(row['step']) < steps)
    _copy_rows(parent_dir / 'grad_shares.csv', run_dir / 'grad_shares.csv', lambda row: int(row['epoch']) <= epoch)
    for log in sorted(parent_dir.glob('*train.log')):
        shutil.copyfile(log, run_dir / f'parent_{log.name}')
    return run_dir


def _copy_rows(src: Path, dst: Path, keep):
    """Copy a CSV's header and the rows `keep` accepts (each a dict of strings), values unchanged."""
    with open(src, newline='') as f_in, open(dst, 'w', newline='') as f_out:
        reader = csv.DictReader(f_in)
        writer = csv.DictWriter(f_out, fieldnames=reader.fieldnames)
        writer.writeheader()
        writer.writerows(row for row in reader if keep(row))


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


def load_vae(vae_id: str, device='cpu', run_dir=None) -> tuple:
    """
    A completed VAE by ID, its weights checked against both recorded hashes.

    Args:
        vae_id:  the run's ID
        device:  where the model goes
        run_dir: a diffusion run holding its own copy, `<run_dir>/configs/vae_config.json` and `<run_dir>/<id>.pt`; None
                 loads `outputs/vae/<id>/vae_config.json` and `model.pt`
    Returns:
        (model in eval mode, its configuration)
    """
    if run_dir is None:
        config_path, weights_path = VAE_ROOT / vae_id / 'vae_config.json', VAE_ROOT / vae_id / 'model.pt'
    else:
        config_path, weights_path = Path(run_dir) / 'configs' / 'vae_config.json', Path(run_dir) / f'{vae_id}.pt'
    for path in (config_path, weights_path):
        if not path.is_file():
            raise FileNotFoundError(f'VAE {vae_id}: {path} does not exist')

    cfg = read_config(config_path.parent)
    if cfg['identity']['id'] != vae_id:
        raise ValueError(f'{config_path} belongs to VAE {cfg["identity"]["id"]}, not {vae_id}')
    model = build_vae(cfg)
    model.load_state_dict(torch.load(weights_path, map_location='cpu', weights_only=True))
    for name, value in content_hashes(model.state_dict(), cfg).items():
        if value != cfg['identity'][name]:
            raise ValueError(f'VAE {vae_id}: {name} of {weights_path} and {config_path} is {value}, '
                             f'{config_path.name} records {cfg["identity"][name]}')
    return model.to(device).eval(), cfg
