import os
import json
import logging
import argparse
from datetime import datetime
from accelerate import Accelerator
import torch
import sys
# Make sure the project root is in sys.path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)
from data.soundspaces import DATASET_DEFAULTS, create_soundspaces_datasets
from data.dataset_collate_fn import scale_collate_fn
from RIRDiffusionModel import RIRDiffusionModel, build_noise_scheduler
from image_encoder import ImageEncoder
from trainer import DiffusionTrainer
from utils.misc import str2bool, filter_threshold, get_git_hash, build_run_header, get_full_path
from utils.run_train_utils import (load_model_config, load_autoencoder, find_parent_run, extension_args, load_parent_checkpoint,
                                   check_extension_record, copy_parent_record, make_dataloader, get_sample_size, create_run_dir,
                                   write_run_record, build_domain_converter, finish_run, run_post_train_eval)

_DEFAULT_CFG     = 'model_config_VisualCond_MP3D.json'

"""
# Replica — the scene dataset has to be named, since matterport3d is the default:
CUDA_VISIBLE_DEVICES=1 python3 ./Projects/Gen-RIR-Diffusion/run_train.py \
    --batch-size 58 --scene-dataset replica \
    --model-config model_config_VisualCond_Replica.json \
    |& tee -a "./Projects/Gen-RIR-Diffusion/outputs/logs/train_$(hostname -s)_$(date +%F_%H-%M-%S).log"

# Smoke test before a long run — one epoch over a meaningful percentage of the dataset,
# with the settings the real run will use:
CUDA_VISIBLE_DEVICES=1 python3 ./Projects/Gen-RIR-Diffusion/run_train.py \
    --batch-size 58 --nSamples 5800 --epochs 1 --post-train-eval false \
    --scene-dataset matterport3d --model-config model_config_VisualCond_MP3D.json

# A new run continuing a saved one from its best epoch to 100 epochs, with all of its settings:
CUDA_VISIBLE_DEVICES=0 python3 ./Projects/Gen-RIR-Diffusion/run_train.py --extend Dec08_00-26-21_dsief08 --epochs 100
"""


# =============================================================================
# Command line
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser()
    # Model configuration
    parser.add_argument('--model-config', type=str, default=_DEFAULT_CFG,
                        help='Path to model config JSON, relative to config/ or absolute')

    # Dataset selection
    parser.add_argument('--scene-dataset', type=str, default='matterport3d',
                        choices=['replica', 'matterport3d'], help='Scene dataset the SoundSpaces RIRs were simulated in')
    parser.add_argument('--data-path', type=str, default=None,
                        help='SoundSpaces RIR root directory (default: per scene dataset)')
    parser.add_argument('--image-root', type=str, default=None,
                        help="Rendered-images root (default: the dataset's); set --rir-view-type and --room-overview-type to none to disable images")
    parser.add_argument('--rir-view-type', type=str, default='rgb', choices=['rgb', 'depth', 'none'],
                        help="Per-pair image type: 'rgb', 'depth', or 'none' to disable")
    parser.add_argument('--room-overview-type', type=str, default='rgb', choices=['rgb', 'depth', 'none'],
                        help="Sensor type for scene-level overview images; 'none' to disable")
    parser.add_argument('--room-overview-config', type=str, help='Replica only — JSON mapping scene → [corner_names]',
                        default='/home/yuvalmad/Projects/Gen-RIR-Diffusion/config/room_overviews/2views_top_mid_small_scenes.json')
    parser.add_argument('--scenes', type=str, nargs='+', default=None,
                        help='Restrict to specific scenes (default: all)')
    parser.add_argument('--use-rt60-condition', type=str2bool, default=True,
                        help='Append precomputed RT60 to the SoundSpaces condition vector (requires 10_precompute_rt60.py)')

    # Training configuration
    parser.add_argument('--batch-size', type=int, default=72)
    parser.add_argument('--epochs', type=int, default=100, help='Total epochs; with --extend, the new run\'s total (parent\'s best epoch included)')
    parser.add_argument('--extend', type=str, default=None, help='Run ID to continue from its best epoch as a new run with all '
                        'its settings; only --epochs, --workers and --post-train-eval are read from the command line')
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--workers', type=int, default=10)
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--n-timesteps', type=int, default=1000)
    parser.add_argument('--checkpoint-freq', type=int, default=5)
    parser.add_argument('--patience', type=int, default=0, help='Stop after this many epochs without a better eval loss (0 disables)')
    parser.add_argument('--eval-freq', type=int, default=1, help='Evaluate every N epochs')
    parser.add_argument('--use-eval', type=str2bool, default=True, help='Use evaluation dataset during training')
    parser.add_argument('--warmup-steps', type=int, default=0, help='Optimizer steps of linear learning-rate warmup; 0 is none')
    parser.add_argument('--grad-clip', type=float, default=None, help='Clip the gradients to this total norm; None is no clipping')
    parser.add_argument('--ema-decay', type=float, default=None,
                        help='Keep an EMA of the weights at this decay, used for evaluation, selection and the saved state_dict; None is no EMA')
    parser.add_argument('--fixed-val-draws', type=str2bool, default=False,
                        help='Evaluate on the same noise and timesteps every epoch, the eval loader unshuffled')

    # Audio / spectrogram — all four default to the scene dataset's values
    parser.add_argument('--sr-target', type=int, default=None, help='Target sampling rate')
    parser.add_argument('--sample-max-sec', type=float, default=0.6, help='Max RIR length in seconds')
    parser.add_argument('--n-fft', type=int, default=None)
    parser.add_argument('--hop-length', type=int, default=None)

    parser.add_argument('--nSamples', type=int, default=None, help='Cap dataset size (None = all)')

    # Quality filters: 'auto' takes the scene dataset's value, 'none' switches one off
    parser.add_argument('--min-rt60', type=filter_threshold, default='auto', help='Drop pairs whose RT60 is below this, in seconds')
    parser.add_argument('--max-scaled-peak', type=filter_threshold, default='auto', help='Drop pairs whose scaled spectrogram peaks above this; 65504 is the half-precision ceiling')
    parser.add_argument('--max-void-indoor', type=filter_threshold, default='auto', help='Drop pairs in enclosed rooms whose own view is emptier than this')
    parser.add_argument('--max-void-outdoor', type=filter_threshold, default='auto', help='Drop pairs in open-to-sky rooms whose own view is emptier than this')
    parser.add_argument('--max-room-void', type=filter_threshold, default='auto', help='Drop enclosed rooms whose four overviews average emptier than this')
    parser.add_argument('--scale-rir', type=str2bool, default=True, help='Flatten each RIR\'s decay at the rate its stored rt60 implies (requires --use-rt60-condition)')
    parser.add_argument('--scale-exponent', type=float, default=1.0, help='Share of the decay --scale-rir flattens; 1 cancels it, 0 leaves the RIR as it is')
    parser.add_argument('--apply-zero-tail', type=str2bool, default=False, help='Zero RIR values after the db-cutoff point')
    parser.add_argument('--db-cutoff', type=float, default=-40.0, help='dB level the zero-tail cutoff point is read at')

    # Data split
    parser.add_argument('--train-ratio', type=float, default=0.7)
    parser.add_argument('--eval-ratio', type=float, default=0.15)
    parser.add_argument('--test-ratio', type=float, default=0.15)
    parser.add_argument('--split-by-room', type=str2bool, default=True, help='Split at scene level to avoid data leakage (default True)')
    parser.add_argument('--random-seed', type=int, default=42)

    # Post-training evaluation
    parser.add_argument('--post-train-eval', type=str2bool, default=True, help='Generate and score the test split once training completes')

    args = parser.parse_args()

    # Resolve the scene-dataset defaults here so run_config.json records the values
    # actually used rather than the Nones that stood in for them.
    d = DATASET_DEFAULTS[args.scene_dataset]
    args.data_path          = args.data_path  or d['rir_root']
    args.image_root         = args.image_root or d['image_root']
    args.mapping_csv        = d['mapping_csv']
    args.geometry_csv       = d['geometry_csv']
    args.max_pairs_per_room = d['max_pairs_per_room']
    args.balance_split_by   = d['balance_split_by']
    for name in ('sr_target', 'sample_max_sec', 'n_fft', 'hop_length'):
        if getattr(args, name) is None:
            setattr(args, name, d[name])
    for name in ('min_rt60', 'max_scaled_peak', 'max_void_indoor', 'max_void_outdoor', 'max_room_void'):
        if getattr(args, name) == 'auto':
            setattr(args, name, d[name])
    # No image type requested: the model is built without an image encoder
    if args.rir_view_type == 'none' and args.room_overview_type == 'none':
        args.image_root = None

    if args.scale_rir and not args.use_rt60_condition:
        parser.error('--scale-rir takes its decay rate from the stored rt60, so it requires --use-rt60-condition.')
    if not args.scale_exponent > 0:
        parser.error(f'--scale-exponent must be positive, got {args.scale_exponent}.')
    if args.eval_freq > args.epochs:
        parser.error(f'--eval-freq {args.eval_freq} over --epochs {args.epochs} never runs an evaluation pass.')
    if args.warmup_steps < 0:
        parser.error(f'--warmup-steps must be 0 or more, got {args.warmup_steps}.')
    if args.grad_clip is not None and not args.grad_clip > 0:
        parser.error(f'--grad-clip must be positive, got {args.grad_clip}.')
    if args.ema_decay is not None and not 0 < args.ema_decay < 1:
        parser.error(f'--ema-decay must lie in (0, 1), got {args.ema_decay}.')
    return args


# =============================================================================
# Main
# =============================================================================

def main():
    started_at = datetime.now()   # inputs written after this are flagged in run_config
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---------- Extension: the parent's settings and its best epoch's state ----------
    parent_dir = parent_run_config = parent_checkpoint = None
    if args.extend:
        parent_dir = find_parent_run(args.extend)
        with open(parent_dir / 'run_config.json') as f:
            parent_run_config = json.load(f)
        args = extension_args(args, parent_dir, parent_run_config)
        parent_checkpoint = load_parent_checkpoint(parent_dir, args.epochs, ema=args.ema_decay is not None)

    git_hash = get_git_hash()

    # ---------- debug mode ----------
    debug_mode = False
    if debug_mode:
        print("\nXXXXXXX\n Running in DEBUG mode!!!! \nXXXXXXX\n")
        args.batch_size = 2
        args.epochs = 2
        args.nSamples = 14
        args.split_by_room = False

    # ---------- Model config ----------
    args.model_config = str(get_full_path(args.model_config, "config"))
    (model_config, ie_config, src_trgt_dist_cond, rir_domain, rir_gain, loss_weighting, c50_loss, edc_loss,
     vae_id, latent_min_std) = load_model_config(args.model_config, args.use_rt60_condition)

    # ---------- Latent: the VAE and the shape it sets, before the datasets load ----------
    autoencoder, sample_size = None, None
    if rir_domain == 'latent':
        # No decay scaling and no STFT in latent mode; recorded as None in run_config.json
        args.scale_rir = args.scale_exponent = args.n_fft = args.hop_length = None
        autoencoder = load_autoencoder(vae_id, args.sr_target, int(args.sr_target * args.sample_max_sec), device,
                                       run_dir=parent_dir)
        latent = autoencoder[1]['latent']
        model_config.update(in_channels=latent['C'], out_channels=latent['C'])
        sample_size = torch.Size([1, latent['T_prime']])

    # ---------- Load datasets ----------
    print("\n----------- Loading datasets... -----------\n")
    rir_view_type      = None if args.rir_view_type      == 'none' else args.rir_view_type
    room_overview_type = None if args.room_overview_type == 'none' else args.room_overview_type
    image_size = ie_config.get('image_size') if ie_config else None
    train_dataset, eval_dataset, test_dataset = create_soundspaces_datasets(
        scene_dataset=args.scene_dataset, rir_root=args.data_path, image_root=args.image_root,
        mapping_csv=args.mapping_csv, geometry_csv=args.geometry_csv,
        max_pairs_per_room=args.max_pairs_per_room, balance_split_by=args.balance_split_by,
        min_rt60=args.min_rt60, max_scaled_peak=args.max_scaled_peak, max_void_indoor=args.max_void_indoor,
        max_void_outdoor=args.max_void_outdoor, max_room_void=args.max_room_void,
        rir_view_type=rir_view_type, image_size=image_size,
        room_overview_type=room_overview_type,
        room_overview_config=args.room_overview_config,
        sample_max_sec=args.sample_max_sec, sr_target=args.sr_target,
        scenes=args.scenes, split_by_room=args.split_by_room,
        train_ratio=args.train_ratio, eval_ratio=args.eval_ratio,
        test_ratio=args.test_ratio, random_seed=args.random_seed, use_rt60=args.use_rt60_condition,
    )

    print(f"Dataset splits: {len(train_dataset)} - {len(eval_dataset)} - {len(test_dataset)}")

    # ---------- Create dataloaders ----------
    collate_fn = scale_collate_fn(sr=args.sr_target, db_cutoff=args.db_cutoff, apply_zero_tail=args.apply_zero_tail,
                                  use_rt60=args.use_rt60_condition)

    train_dataloader = make_dataloader(train_dataset, args, collate_fn, 'train')
    eval_dataloader  = make_dataloader(eval_dataset, args, collate_fn, 'eval')

    if sample_size is None:
        sample_size = get_sample_size(train_dataloader, rir_domain, args.n_fft, args.hop_length)
    run_header = build_run_header(args, ie_config, git_hash, model_config, sample_size)
    print(f"\nxxxxxxx\nDataloader splits: {len(train_dataloader)} - {len(eval_dataloader)}\nxxxxxxx\n")


    # ---------- Model ----------
    image_encoder = None
    if args.image_root is not None:
        assert ie_config is not None, "image_encoder_config missing from model config JSON"
        cross_attention_dim = model_config['encoder_hidden_dims'][-1]
        image_encoder = ImageEncoder(out_dim=cross_attention_dim, **ie_config)
        print(f"\nImageEncoder: DA3 ViT-{ie_config['model_variant']}, out_dim={cross_attention_dim}, "
              f"~{image_encoder.n_tokens(n_img=1)} tokens per sample\n")

    model = RIRDiffusionModel(
        device=device,
        sample_size=sample_size,
        n_timesteps=args.n_timesteps,
        image_encoder=image_encoder,
        **model_config,
    )
    model.config['src_trgt_dist_cond'] = src_trgt_dist_cond
    model.config['rir_domain'] = rir_domain
    model.config['rir_gain'] = rir_gain
    model.config['latent_min_std'] = latent_min_std
    model.config['loss_weighting'] = loss_weighting
    model.config['c50_loss'] = c50_loss
    model.config['edc_loss'] = edc_loss
    print("\n---------- Initialized model ----------\n")

    # Scheduler
    noise_scheduler = build_noise_scheduler(model.config)
    # Optimizer
    optimizer = torch.optim.AdamW(model.get_model_params(), lr=args.lr)
    # Accelerator
    accelerator = Accelerator()

    # ---------- Run folder and record; the domain converter is read back from the record ----------
    run_dir = create_run_dir(accelerator)
    if accelerator.is_main_process:
        write_run_record(run_dir, args, model, ie_config, git_hash, (train_dataset, eval_dataset, test_dataset), started_at,
                         vae_config=autoencoder[1] if autoencoder else None, parent_dir=parent_dir)
        if parent_dir is not None:
            check_extension_record(run_dir, parent_run_config)
            copy_parent_record(run_dir, parent_dir)
    accelerator.wait_for_everyone()
    domain_converter = build_domain_converter(run_dir, model, autoencoder)

    # Trainer
    trainer = DiffusionTrainer(
        device=device,
        logdir=run_dir,
        domain_converter=domain_converter,
        model=model,
        noise_scheduler=noise_scheduler,
        optimizer=optimizer,
        accelerator=accelerator,
        lr=args.lr,
        epochs=args.epochs,
        checkpoint_freq=args.checkpoint_freq,
        patience=args.patience,
        eval_freq=args.eval_freq,
        run_header=run_header,
        src_trgt_dist_cond=src_trgt_dist_cond,
        loss_weighting=loss_weighting,
        c50_loss=c50_loss,
        edc_loss=edc_loss,
        warmup_steps=args.warmup_steps,
        grad_clip=args.grad_clip,
        ema_decay=args.ema_decay,
        fixed_val_draws=args.fixed_val_draws,
        random_seed=args.random_seed,
    )
    if parent_checkpoint is not None:
        trainer.restore(parent_checkpoint)
        msg = f"Extending {args.extend} from its epoch {parent_checkpoint['epoch']}, step {parent_checkpoint['step']}"
        logging.info(msg)
        print(f'\n---------- {msg} ----------\n')

    # ---------- Train ----------
    print("\n---------- Starting training... ----------\n")
    trainer.train(train_dataloader=train_dataloader, eval_dataloader=eval_dataloader)

    # ---------- Finish the run ----------
    if accelerator.is_main_process:
        model_path = finish_run(run_dir)
        print(f'\n---------- Run saved at {model_path} ----------\n')

        if args.post_train_eval:
            model = None   # the last reference main holds, so the GPU can be released
            run_post_train_eval(model_path, args.batch_size, accelerator, trainer)

    # ---------- Distroy Process Group ----------
    # Wait for main process to finish saving files
    accelerator.wait_for_everyone()

    # Clean up distributed training (optional but recommended)
    if accelerator.num_processes > 1:
        import torch.distributed as dist
        if dist.is_initialized():
            dist.destroy_process_group()

if __name__ == '__main__':
    main()
