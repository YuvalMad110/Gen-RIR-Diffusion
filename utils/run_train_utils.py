"""
The sub-functions run_train.py's main is built from: the model configuration and a latent run's VAE, the extension of a
saved run, the data loaders, the run folder and its record, and the post-training evaluation.
"""

import os
import gc
import json
import shutil
import logging
import argparse
from pathlib import Path
import torch
from torch.utils.data import DataLoader, Subset
from data.soundspaces import DATASET_DEFAULTS
from RIRDiffusionModel import check_required_keys
from utils.misc import get_timestamped_logdir
from utils.epoch_subset_sampler import EpochSubsetSampler
from utils.io_utils import save_run_config, save_split_identities, mark_inputs_modified_during_run
from utils.domain_conversion import DomainConverter, check_vae_signal
from vae.vae_handler import VAE_ROOT, check_precision, load_vae

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUTS      = PROJECT_ROOT / 'outputs'


# =============================================================================
# Model configuration
# =============================================================================

# The signal the model diffuses on; sets the UNet's channel count and sample_size
RIR_DOMAINS = ('spectrogram', 'waveform', 'latent')


def load_model_config(config_path, use_rt60_condition=False):
    """Load and prepare model config.

    Pops image_encoder_config into ie_config, converts image_size to tuple, and pops the keys the
    RIRDiffusionModel constructor does not accept: src_trgt_dist_cond (consumed here to compute
    input_cond_dim), the signal representation, the latent settings and the loss term settings.

    A latent config names its VAE (autoencoder) and s_c's threshold (latent_min_std), sets rir_gain
    to null, leaves in_channels and out_channels to the VAE, and carries no rt60_binary weighting,
    c50_loss or edc_loss; any other config sets neither latent key.

    Returns:
        (model_config, ie_config, src_trgt_dist_cond, rir_domain, rir_gain, loss_weighting, c50_loss, edc_loss,
         autoencoder, latent_min_std)
    """
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Model configuration file not found: {config_path}")
    with open(config_path) as f:
        model_config = json.load(f)
    # Strip comment keys (any key starting with "_" is treated as a comment)
    model_config = {k: v for k, v in model_config.items() if not k.startswith('_')}
    check_required_keys(model_config, config_path)
    rir_domain = model_config.pop('rir_domain')
    if rir_domain not in RIR_DOMAINS:
        raise ValueError(f"Unknown rir_domain '{rir_domain}'; expected one of {sorted(RIR_DOMAINS)}")
    latent = rir_domain == 'latent'

    # ---------- Latent settings: the VAE's ID and s_c's threshold, read by the latent branch alone ----------
    autoencoder    = model_config.pop('autoencoder', None)
    latent_min_std = model_config.pop('latent_min_std', None)
    if latent and (autoencoder is None or latent_min_std is None):
        raise ValueError(f"a latent config needs 'autoencoder' and 'latent_min_std'; got {autoencoder}, {latent_min_std}")
    if not latent and (autoencoder is not None or latent_min_std is not None):
        raise ValueError(f"'autoencoder' and 'latent_min_std' belong to latent configs; rir_domain is '{rir_domain}'")
    if latent and ({'in_channels', 'out_channels'} & set(model_config)):
        raise ValueError("a latent config leaves in_channels and out_channels to the VAE's C; remove them")

    # x_0 is multiplied by this before noising and divided by it after denoising, so the schedule
    # sees a standard deviation near 1; 1.0 leaves the amplitude as the collate produced it.
    # The latent is normalised per channel instead, and records it as null
    rir_gain = model_config.pop('rir_gain')
    if latent and rir_gain is not None:
        raise ValueError(f"a latent config sets rir_gain to null, got {rir_gain}")
    if not latent and not rir_gain > 0:
        raise ValueError(f"rir_gain must be positive, got {rir_gain}")
    # input_cond_dim: base 9-dim + 1 for RT60 if enabled; +1 if src_trgt_dist_cond
    src_trgt_dist_cond = model_config.pop('src_trgt_dist_cond')
    base_dim = 10 if use_rt60_condition else 9
    model_config['input_cond_dim'] = base_dim + (1 if src_trgt_dist_cond else 0)
    ie_config = model_config.pop('image_encoder_config', None)
    if ie_config and 'image_size' in ie_config:
        ie_config['image_size'] = tuple(ie_config['image_size'])
    loss_weighting = model_config.pop('loss_weighting', None)
    if loss_weighting is not None and loss_weighting.get('method') == 'rt60_binary' and not use_rt60_condition:
        raise ValueError("loss_weighting 'rt60_binary' requires use_rt60_condition=True (batch['rt60'] must be present)")
    c50_loss = resolve_c50_loss(model_config.pop('c50_loss', None))
    edc_loss = model_config.pop('edc_loss', None)
    # The EDC_LOSS_DEFAULTS weights were measured against the epsilon loss of the linear schedule; any other
    # schedule or target changes the noise loss's gradient, and so the weight
    schedule, target = model_config['beta_schedule'], model_config['prediction_type']
    if (schedule, target) != ('linear', 'epsilon') and edc_loss is not None and 'weight' not in edc_loss:
        raise ValueError(f"edc_loss gives no 'weight', and its default weights hold only for beta_schedule 'linear' with "
                         f"prediction_type 'epsilon', where they were measured; this config uses '{schedule}' with "
                         f"'{target}'. Measure the weight with debug/edc_weight_probe.py on a model trained with them.")
    edc_loss = resolve_edc_loss(edc_loss)

    # rt60_binary masks frames on the waveform's time axis, not the latent's; the acoustic terms wait for the decoder
    # inside the training step
    if latent and loss_weighting is not None and loss_weighting.get('method') == 'rt60_binary':
        raise ValueError("loss_weighting 'rt60_binary' is not defined on the latent's frame axis")
    if latent and (c50_loss is not None or edc_loss is not None):
        raise ValueError("c50_loss and edc_loss are not implemented in latent mode; set both to null")
    return (model_config, ie_config, src_trgt_dist_cond, rir_domain, rir_gain, loss_weighting, c50_loss, edc_loss,
            autoencoder, latent_min_std)


# ---------- Clarity term ----------
# Settings of the clarity loss term that the config may leave out; 'weight' has no default
C50_LOSS_DEFAULTS = {'min_snr_gamma': 5.0, 'snr_power': 1.0, 'eps': 1e-10}


def resolve_c50_loss(c50_loss):
    """The clarity loss settings with the omitted ones filled in.

    Args:
        c50_loss: The config's c50_loss value, or None when the term is off

    Returns:
        A dict carrying weight, min_snr_gamma and eps, or None. Raises when 'weight' is missing
        or a key is not one the trainer reads.
    """
    if c50_loss is None:
        return None
    unknown = set(c50_loss) - set(C50_LOSS_DEFAULTS) - {'weight'}
    if unknown:
        raise ValueError(f"Unknown c50_loss keys: {sorted(unknown)}; "
                         f"expected 'weight' and any of {sorted(C50_LOSS_DEFAULTS)}")
    if 'weight' not in c50_loss:
        raise ValueError("c50_loss requires 'weight', the factor the clarity term enters the loss with")
    return {**C50_LOSS_DEFAULTS, **c50_loss}


# ---------- Decay-curve term ----------
# Settings of the decay-curve loss term that the config may leave out, per error form.
EDC_LOSS_DEFAULTS = {
    'db':     {'weight': 1.58e-4, 'floor_db': 30.0, 'min_snr_gamma': 5.0, 'snr_power': 1.0, 'min_post_peak_ms': 250.0, 'energy_floor': 1e-20},
    'linear': {'weight': 3.28, 'min_snr_gamma': 5.0, 'snr_power': 1.0, 'min_post_peak_ms': 250.0, 'energy_floor': 1e-20},
}


def resolve_edc_loss(edc_loss):
    """The decay-curve loss settings with the omitted ones filled in from the chosen form.

    Args:
        edc_loss: The config's edc_loss value, or None when the term is off

    Returns:
        A dict carrying form, weight and the form's own settings, or None. Raises when the form is
        not one of EDC_LOSS_DEFAULTS, a key is not one that form reads, or the weight is neither
        given nor yet measured for that form.
    """
    if edc_loss is None:
        return None
    form = edc_loss.get('form', 'db')
    if form not in EDC_LOSS_DEFAULTS:
        raise ValueError(f"Unknown edc_loss form '{form}'; expected one of {sorted(EDC_LOSS_DEFAULTS)}")

    defaults = EDC_LOSS_DEFAULTS[form]
    unknown  = set(edc_loss) - set(defaults) - {'form'}
    if unknown:
        raise ValueError(f"Unknown edc_loss keys for form '{form}': {sorted(unknown)}; "
                         f"expected 'form' and any of {sorted(defaults)}")

    resolved = {**defaults, **edc_loss, 'form': form}
    if resolved['weight'] is None:
        raise ValueError(f"edc_loss form '{form}' carries no measured default weight; set 'weight' "
                         f"from debug/edc_weight_probe.py")
    return resolved


# ---------- Autoencoder of a latent run ----------
def load_autoencoder(vae_id, sr, n_samples, device, run_dir=None) -> tuple:
    """A latent run's VAE, frozen on device, after checking the process runs in TF32: from outputs/vae/<vae_id>/, or
    from the copy a diffusion run holds when run_dir is given (an extension's parent).

    Raises unless the VAE was trained at sample rate sr on RIRs of n_samples samples.

    Returns:
        (VAE in eval mode with requires_grad off, its vae_config)
    """
    check_precision('tf32')
    vae, vae_config = load_vae(vae_id, device=device, run_dir=run_dir)
    check_vae_signal(vae_config, sr, n_samples)
    return vae.requires_grad_(False), vae_config


# =============================================================================
# Extension: a new run continuing a saved one from its best epoch
# =============================================================================

# Read from the command line in an extension; every other setting is the parent's
EXTENSION_ARGS = ('epochs', 'workers', 'post_train_eval')


def find_parent_run(run_id) -> Path:
    """The folder of run_id in outputs/not_completed/ or outputs/finished/; raises unless it is in exactly one."""
    found = [OUTPUTS / sub / run_id for sub in ('not_completed', 'finished') if (OUTPUTS / sub / run_id).is_dir()]
    if not found:
        raise FileNotFoundError(f'run {run_id} is in neither {OUTPUTS / "not_completed"} nor {OUTPUTS / "finished"}')
    if len(found) > 1:
        raise ValueError(f'run {run_id} is ambiguous: both {found[0]} and {found[1]} exist')
    return found[0]


def extension_args(args, parent_dir: Path, parent_run_config: dict) -> argparse.Namespace:
    """The settings of a run extending parent_dir: the parent's recorded args with EXTENSION_ARGS from the command line,
    `extend` naming the parent, and the model and room-overview configs read from the parent's own copies in configs/."""
    extension = argparse.Namespace(**parent_run_config['args'])
    for name in EXTENSION_ARGS:
        setattr(extension, name, getattr(args, name))
    extension.extend = args.extend
    extension.model_config = str(parent_dir / 'configs' / 'model_config_original.json')
    if extension.room_overview_config is not None:
        extension.room_overview_config = str(parent_dir / 'configs' / 'room_overview_config.json')
    return extension


def load_parent_checkpoint(parent_dir: Path, epochs: int, ema: bool) -> dict:
    """
    The parent's model_best.pth.tar on the CPU, its history cut at its best epoch.

    Raises unless it carries every state an exact continuation needs (`step`, `scaler` and, with an EMA,
    `raw_state_dict`), its best epoch holds the lowest validation loss of its history up to it, and epochs lies beyond it.

    Args:
        parent_dir: the parent's run folder
        epochs:     the new run's total
        ema:        whether the parent kept an EMA of its weights
    """
    path = parent_dir / 'model_best.pth.tar'
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)

    # ---------- Every state the continuation restores ----------
    missing = [key for key in ('step', 'scaler', *(('raw_state_dict',) if ema else ())) if key not in checkpoint]
    if missing:
        raise ValueError(f'{path} lacks {", ".join(missing)}: it predates the checkpoints that keep every training state, '
                         f'and cannot be continued exactly')

    # ---------- Its best epoch agrees with its history ----------
    epoch, eval_loss = checkpoint['epoch'], checkpoint['losses_per_epoch']['eval_loss']
    if len(eval_loss) < epoch or eval_loss[epoch - 1] != min(loss for loss in eval_loss[:epoch] if loss is not None):
        raise ValueError(f'{path} names epoch {epoch} as its best, but its validation history ({len(eval_loss)} epochs) '
                         f'does not hold its lowest loss there')
    if epochs <= epoch:
        raise ValueError(f'--epochs {epochs} does not go beyond the parent\'s best epoch {epoch}')

    checkpoint['losses_per_epoch'] = {key: values[:epoch] for key, values in checkpoint['losses_per_epoch'].items()}
    return checkpoint


def check_extension_record(run_dir, parent_run_config: dict) -> None:
    """Raise, deleting the new run folder, unless the run_config.json just written matches the parent's in split, model
    config, image-encoder config and VAE: today's code and input files rebuilt what the parent trained on."""
    with open(os.path.join(run_dir, 'run_config.json')) as f:
        record = json.load(f)
    differ = [key for key in ('split_id', 'model_config', 'image_encoder_config', 'autoencoder')
              if record[key] != parent_run_config[key]]
    if differ:
        shutil.rmtree(run_dir)
        raise ValueError(f'the rebuilt {", ".join(differ)} differ from the parent\'s; the run would not continue it')


def copy_parent_record(run_dir, parent_dir: Path) -> None:
    """Copy the parent's logs (*train.log) into the run folder and its run records (run_config.json and the
    parent_*run_config.json it holds) into configs/, each name prefixed parent_, so a chain of extensions keeps every
    ancestor's."""
    for log in sorted(parent_dir.glob('*train.log')):
        shutil.copyfile(log, os.path.join(run_dir, f'parent_{log.name}'))
    for record in [parent_dir / 'run_config.json', *sorted((parent_dir / 'configs').glob('*run_config.json'))]:
        shutil.copyfile(record, os.path.join(run_dir, 'configs', f'parent_{record.name}'))


# =============================================================================
# Diagnostics
# =============================================================================

def num_workers_test(dataset, nWorkers=[0,1,4,8,10, 12, 14, 16,18], batch_size=16):
    """
    Test the performance of different number of workers for DataLoader.
    """
    import time
    print('\n\n*********  Starting num-workers test!!... *********\n\n')
    for nWorker in nWorkers:
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=nWorker,
            collate_fn=None,
            drop_last=True,
            pin_memory=torch.cuda.is_available(),
        )
        start_time = time.time()
        for _ in dataloader:
            pass
        elapsed_time = time.time() - start_time
        print(f"Number of workers: {nWorker}, Time taken: {elapsed_time:.2f} seconds")


# =============================================================================
# Data loading
# =============================================================================

def make_dataloader(dataset, args, collate_fn, split: str) -> DataLoader:
    """
    Build the 'train' or 'eval' DataLoader. Without --nSamples each covers its whole split, shuffled.

    With --nSamples, training draws nSamples new random rows each epoch (EpochSubsetSampler). Eval keeps one random
    subset, drawn once at random_seed, of the size nSamples implies at the split ratios and at least one batch; it is
    drawn rather than cut from the front because rows are grouped by room. It is shuffled unless --fixed-val-draws, which
    needs the same order every evaluation.
    """
    loader_kwargs = dict(batch_size=args.batch_size, num_workers=args.workers, collate_fn=collate_fn,
                         pin_memory=torch.cuda.is_available())

    # ---------- Train: a new subset every epoch ----------
    if split == 'train':
        if args.nSamples and args.nSamples < len(dataset):
            sampler = EpochSubsetSampler(len(dataset), args.nSamples)
            return DataLoader(dataset, sampler=sampler, drop_last=True, **loader_kwargs)
        return DataLoader(dataset, shuffle=True, drop_last=True, **loader_kwargs)

    # ---------- Eval: one fixed subset ----------
    if split != 'eval':
        raise ValueError(f"split must be 'train' or 'eval', got {split!r}")
    if args.nSamples:
        n_eval = max(args.batch_size, round(args.nSamples * args.eval_ratio / args.train_ratio))
        if n_eval < len(dataset):
            generator = torch.Generator().manual_seed(args.random_seed)
            dataset = Subset(dataset, torch.randperm(len(dataset), generator=generator)[:n_eval].tolist())
    return DataLoader(dataset, shuffle=not args.fixed_val_draws, drop_last=False, **loader_kwargs)


def get_sample_size(dataloader, rir_domain, n_fft, hop_length):
    """The spatial shape the UNet operates on, taken from one batch of the training data.

    A waveform run presents the RIR as a 1 x T image. A spectrogram run uses the STFT's frequency
    and frame counts, computed from n_fft and hop_length, or the batch's own trailing dimensions
    when the collate already returns spectrograms.
    """
    for batch in dataloader:
        rir = batch['rir']
        if rir.ndim >= 3:
            return rir.shape[2:]
        if rir_domain == 'waveform':
            return torch.Size([1, rir.shape[-1]])
        n_freq = n_fft // 2 + 1
        n_frames = rir.shape[-1] // hop_length + 1
        return torch.Size([n_freq, n_frames])


# =============================================================================
# Run folder
# =============================================================================

def create_run_dir(accelerator) -> str:
    """Create the run's folder under outputs/not_completed, with plots/ and configs/, and log to its train.log."""
    run_dir = get_timestamped_logdir('outputs/not_completed')
    if accelerator.is_main_process:
        os.makedirs(run_dir)
        os.makedirs(os.path.join(run_dir, 'plots'))
        os.makedirs(os.path.join(run_dir, 'configs'))
        logging.basicConfig(filename=os.path.join(run_dir, 'train.log'), level=logging.DEBUG,
                            format='%(asctime)s - %(message)s')
        logging.getLogger('matplotlib').setLevel(logging.WARNING)
    return run_dir


def write_run_record(run_dir, args, model, ie_config, git_hash, datasets, started_at, vae_config=None,
                     parent_dir=None) -> None:
    """Write what defines the run, before training starts: run_config.json, the split identities and configs/.

    A latent run (vae_config given) also records its VAE's id and sha256 in run_config.json and copies the VAE into the
    run, configs/vae_config.json and <run>/<VAE ID>.pt, the copy inference loads: from outputs/vae/<VAE ID>/, or from
    the parent's own copy in an extension (parent_dir given).
    """
    train_dataset, _, test_dataset = datasets
    identity = vae_config['identity'] if vae_config is not None else None
    autoencoder = {'id': identity['id'], 'sha256': identity['sha256']} if identity else None
    save_run_config(run_dir, args, model.config, ie_config, git_hash, train_dataset, started_at,
                    DATASET_DEFAULTS[args.scene_dataset], test_dataset=test_dataset, autoencoder=autoencoder)
    save_split_identities(run_dir, datasets)

    configs_dir = os.path.join(run_dir, 'configs')
    with open(os.path.join(configs_dir, 'model_config.json'), 'w') as f:
        json.dump(model.config, f, indent=2)
    shutil.copy(args.model_config, os.path.join(configs_dir, 'model_config_original.json'))
    if args.room_overview_config is not None:
        shutil.copy(args.room_overview_config, os.path.join(configs_dir, 'room_overview_config.json'))

    if identity is not None:
        if parent_dir is None:
            config_src, weights_src = VAE_ROOT / identity['id'] / 'vae_config.json', VAE_ROOT / identity['id'] / 'model.pt'
        else:
            config_src, weights_src = parent_dir / 'configs' / 'vae_config.json', parent_dir / f"{identity['id']}.pt"
        shutil.copy(config_src, os.path.join(configs_dir, 'vae_config.json'))
        shutil.copy(weights_src, os.path.join(run_dir, f"{identity['id']}.pt"))


def build_domain_converter(run_dir, model, autoencoder=None) -> DomainConverter:
    """The run's DomainConverter, read from the run_config.json just written, checked against the model.

    autoencoder is a latent run's (VAE, vae_config), as load_autoencoder returns them; None otherwise.
    """
    with open(os.path.join(run_dir, 'run_config.json')) as f:
        domain_converter = DomainConverter.from_run_config(json.load(f), autoencoder=autoencoder)
    domain_converter.check_model(model)
    return domain_converter


def finish_run(run_dir) -> str:
    """Record whether an input changed during training, then move the run folder to outputs/finished.

    Returns:
        The run folder's new path.
    """
    mark_inputs_modified_during_run(run_dir)
    finished_dir = os.path.join(os.path.dirname(os.path.dirname(run_dir)), 'finished', os.path.basename(run_dir))
    shutil.move(run_dir, finished_dir)
    return finished_dir


# =============================================================================
# Post-training evaluation
# =============================================================================

# The sampler every run is generated and scored with, matching the golden run
POST_TRAIN_EVAL_SAMPLER = {'num_inference_steps': 200, 'guidance_scale': 2.0, 'seed': 42}

# Generation carries no gradients, so it takes this multiple of the training batch size
POST_TRAIN_EVAL_BATCH_FACTOR = 1.5


def _release_training_memory(accelerator, trainer) -> float:
    """Release the GPU memory training held and return what stays reserved, in GiB."""
    accelerator.free_memory(trainer.model, trainer.optimizer)
    trainer.model = trainer.optimizer = None
    gc.collect()
    if not torch.cuda.is_available():
        return 0.0
    torch.cuda.empty_cache()
    return torch.cuda.memory_reserved() / 1024 ** 3


def run_post_train_eval(model_dir: str, train_batch_size: int, accelerator, trainer) -> None:
    """Generate the test split and score it, on the device training just finished with."""
    import subprocess

    evaluation_dir = PROJECT_ROOT / 'evaluation'
    sampler = POST_TRAIN_EVAL_SAMPLER
    commands = [
        ['python3', os.path.join(evaluation_dir, 'pre_generate.py'),
         '--run-dir', model_dir, '--use-ddim',
         '--num-inference-steps', str(sampler['num_inference_steps']),
         '--guidance-scale', str(sampler['guidance_scale']),
         '--seed', str(sampler['seed']),
         '--batch-size', str(int(train_batch_size * POST_TRAIN_EVAL_BATCH_FACTOR))],
        ['python3', os.path.join(evaluation_dir, 'run_evaluation.py'), '--run-dir', model_dir],
    ]

    reserved = _release_training_memory(accelerator, trainer)
    print(f'\n---------- Post-training evaluation: {reserved:.2f} GiB reserved after release ----------')

    for index, command in enumerate(commands):
        print(f"\n---------- {' '.join(command)} ----------\n")
        if subprocess.run(command, check=False).returncode == 0:
            continue
        print('\n---------- Evaluation failed; training finished and is saved. Run: ----------')
        for remaining in commands[index:]:
            print('  ' + ' '.join(remaining))
        return
