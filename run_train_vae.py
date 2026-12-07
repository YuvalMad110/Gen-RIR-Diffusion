"""
Train one RIR VAE (plans/vae_plan.md): a new run in outputs/vae/not_completed/<id>/, moved to outputs/vae/<id>/ when it
completes. The precision is set before torch is imported: `fp32` disables TF32 in every kernel (NVIDIA_TF32_OVERRIDE=0),
`tf32` turns it on in cuDNN and cuBLAS.

# New run of the default length (100 epochs); the decay starts at 0.8 · epochs
CUDA_VISIBLE_DEVICES=0 python3 run_train_vae.py --beta 1e-3
# A stopped run continued, here to a new total of 150 epochs
CUDA_VISIBLE_DEVICES=0 python3 run_train_vae.py --resume vae_Dec01_10-00-00_dsief07 --epochs 150
# A new run continuing a completed one from the state before its decay (checkpoint_decay_start.pt), to 200 epochs
CUDA_VISIBLE_DEVICES=0 python3 run_train_vae.py --extend vae_Dec02_03-41-02_dsief06 --epochs 200
# Flow check: the whole lifecycle on a few batches over 2 epochs
CUDA_VISIBLE_DEVICES=0 python3 run_train_vae.py --debug
"""

import argparse
import json
import os
import sys
from pathlib import Path

PRECISIONS    = ('fp32', 'tf32')
ROOT          = Path(__file__).resolve().parent
MODEL_CONFIG  = ROOT / 'config' / 'vae_model.json'     # model defaults: signal, latent, architecture
VAE_ROOT      = ROOT / 'outputs' / 'vae'                # completed runs
NOT_COMPLETED = VAE_ROOT / 'not_completed'
DEBUG_EPOCHS  = 2
DEBUG_BATCHES = 4                   # per pass: training, validation, latent statistics

TRAINING_DEFAULTS = {
    'loss': {
        'alpha':          0.5,
        'delta':          1e-5,
        'w_spec':         0.2,
        'w_band':         0.3,
        'spec_windows':   [32, 128, 512, 1024], # 2, 8, 32, 64 ms
        'floor_db':       -50.0,
        'band_floor_db':  -45.0,
        'beta':           0.0,
    },
    'training': {
        'precision':      'tf32',
        'optimizer':      'adamw',
        'lr':             1.5e-4,
        'betas':          [0.9, 0.99],
        'weight_decay':   0.0,
        'batch_size':     32,
        'workers':        16,
        'warmup_steps':   1000,
        'decay_share':    0.2,
        'epochs':         100,
        'grad_clip':      1e5,
        'selection':      'val_reconstruction',
        'seed':           42,
        'debug_batches':  None,
    },
    'data': {
        'scene_dataset':      'matterport3d',
        'split_id':           '2a27d99b498d',
        'max_pairs_per_room': 100,
        'seed':               42,
    },
}


# =============================================================================
# Command line
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser(description='Train one RIR VAE.')

    # Swept settings; unset keeps the default (config/vae_model.json, TRAINING_DEFAULTS)
    parser.add_argument('--h', type=int, help='samples per latent frame: 16, 32 or 64')
    parser.add_argument('--C', type=int, help='latent channels')
    parser.add_argument('--beta', type=float, help='KL weight β')
    parser.add_argument('--encoder-inputs', choices=('wav', 'wav+stft', 'wav+comp', 'wav+f'))
    parser.add_argument('--alpha', type=float, help='plain share of the waveform term')
    parser.add_argument('--w-spec', type=float, help='weight of the spectrogram term')
    parser.add_argument('--w-band', type=float, help='weight of the band EDC term')
    parser.add_argument('--epochs', type=int, help='total epochs, the decay starting at 0.8 · epochs; unset, the default '
                                                   '(a resumed run keeps its own)')
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--lr', type=float, help='peak learning rate')
    parser.add_argument('--precision', choices=PRECISIONS,
                        help=f'training precision (default {TRAINING_DEFAULTS["training"]["precision"]})')

    # Run
    parser.add_argument('--resume', metavar='ID', help='continue not_completed/<ID>/ from its last checkpoint; it takes no '
                                                       'swept setting but --epochs')
    parser.add_argument('--extend', metavar='ID', help='a new run continuing the completed run <ID> from its '
                                                       'checkpoint_decay_start.pt to the total --epochs, which it requires; it '
                                                       'takes no other swept setting')
    parser.add_argument('--debug', action='store_true', help=f'the whole lifecycle on {DEBUG_BATCHES} batches per pass over '
                                                             f'{DEBUG_EPOCHS} epochs; the ID ends in _debug')
    args = parser.parse_args()

    if args.resume and args.extend:
        parser.error('--resume continues a run in training, --extend starts a new one from a completed run: give one')
    if args.debug and (args.resume or args.extend or args.epochs is not None):
        parser.error(f'--debug starts a new run of {DEBUG_EPOCHS} epochs: it takes neither --resume, --extend nor --epochs')
    if args.extend and args.epochs is None:
        parser.error('--extend needs --epochs, the new run\'s total')
    if args.epochs is not None and args.epochs < 1:
        parser.error(f'--epochs must be at least 1, got {args.epochs}')
    return args


# =============================================================================
# Precision, before torch is imported
# =============================================================================

def run_precision(args) -> str:
    """The run's precision, read without torch: the one a resumed run or an extended parent recorded, else --precision, else
    TRAINING_DEFAULTS'."""
    if args.resume or args.extend:
        path = (NOT_COMPLETED / args.resume if args.resume else VAE_ROOT / args.extend) / 'vae_config.json'
        if not path.is_file():
            raise FileNotFoundError(f'no {"run to resume" if args.resume else "completed run to extend"}: {path} does not exist')
        with open(path) as f:
            return json.load(f)['training']['precision']
    return args.precision or TRAINING_DEFAULTS['training']['precision']


def set_precision_env(precision: str):
    """`fp32`: NVIDIA_TF32_OVERRIDE=0, TF32 off in every cuDNN and cuBLAS kernel. `tf32`: the variable removed, so the
    allow_tf32 flags set after the import decide."""
    if 'torch' in sys.modules:
        raise RuntimeError('the precision must be set before torch is imported')
    if precision == 'fp32':
        os.environ['NVIDIA_TF32_OVERRIDE'] = '0'
    else:
        os.environ.pop('NVIDIA_TF32_OVERRIDE', None)


# =============================================================================
# Defaults
# =============================================================================

def load_defaults() -> dict:
    """The defaults a new run resolves from: config/vae_model.json's sections, then TRAINING_DEFAULTS'."""
    with open(MODEL_CONFIG) as f:
        return {**json.load(f), **TRAINING_DEFAULTS}


# =============================================================================
# Main
# =============================================================================

def main():
    args = parse_args()
    precision = run_precision(args)
    set_precision_env(precision)

    # ---------- Imports that load torch, after the precision is set ----------
    import torch
    from vae.vae_data import build_vae_data, data_record
    from vae.vae_handler import (FLAGS, build_loss, build_vae, create_extension, create_run, extension_config, resolve_config,
                                 resume_run, run_label)
    from vae.vae_trainer import VAETrainer
    if precision == 'tf32':
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True    # whatever the container's defaults

    # ---------- Configuration ----------
    defaults = load_defaults()
    if args.resume or args.extend:
        given = [name for name in FLAGS if name != 'epochs' and getattr(args, name) is not None]
        if given:
            raise ValueError(f'--{"resume" if args.resume else "extend"} takes no swept setting but --epochs; given: '
                             f'{", ".join(given)}')
    if args.resume:
        run_dir, cfg = resume_run(args.resume, args.epochs)
    elif args.extend:
        cfg = extension_config(args.extend, args.epochs)
    else:
        cfg = resolve_config(defaults, **{name: getattr(args, name) for name in FLAGS})
        if args.debug:
            cfg['training'].update(epochs=DEBUG_EPOCHS, debug_batches=DEBUG_BATCHES)

    # ---------- Data ----------
    vae_data = build_vae_data(cfg)

    # ---------- Run directory ----------
    if args.extend:
        run_dir = create_extension(args.extend, cfg, run_label(cfg, defaults), data_record(vae_data, cfg))
    elif not args.resume:
        run_dir = create_run(cfg, run_label(cfg, defaults), data_record(vae_data, cfg), debug=args.debug)

    # ---------- Model, loss, trainer ----------
    torch.manual_seed(cfg['training']['seed'])
    trainer = VAETrainer(build_vae(cfg), build_loss(cfg), cfg, run_dir, vae_data)
    if args.resume or args.extend:
        trainer.resume()

    # ---------- Train, then complete ----------
    final_dir = trainer.train()
    print(f'completed: {final_dir}' if final_dir else f'stopped; the run stays in {run_dir}')


if __name__ == '__main__':
    main()
