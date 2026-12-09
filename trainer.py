import os
import math
import time
import datetime
import logging
import contextlib
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.amp import autocast, GradScaler
from torch.optim.lr_scheduler import LambdaLR
from utils.misc import save_metric, plot_signals
from utils.signal_proc import batch_c50, batch_edc_error
from utils.dataset_utils import build_condition_tensor
from tqdm import tqdm
from diffusers import DDPMScheduler
from diffusers.training_utils import EMAModel

# ToDo:
#     - use UNet2DConditionModel with the block_out_channels=(32, 64, 128, 128) (duplicate first/last block from up_block_types and down_block_types)
#     - try transformer based model
#     - try different scheduler
#     - understand whether a conditioning encoder is necessary
#     - use RT60(freq)

class DiffusionTrainer():
    def __init__(self,
                 device,
                 logdir,
                 domain_converter,
                 lr=1e-4,
                 epochs=20,
                 checkpoint_freq=10,
                 eval_freq=5,
                 model=None,
                 optimizer=None,
                 noise_scheduler=None,
                 accelerator=None,
                 run_header="",
                 src_trgt_dist_cond=False,
                 loss_weighting=None,
                 c50_loss=None,
                 edc_loss=None,
                 patience=15,
                 warmup_steps=0,
                 grad_clip=None,
                 ema_decay=None,
                 fixed_val_draws=False,
                 random_seed=42):
        """
        Args:
            logdir:           The run folder, created by run_train; the model and the plots are written there
            domain_converter: The run's DomainConverter: waveform <-> model signal, and the sample rate
            warmup_steps:     Optimizer steps of linear learning-rate warmup, lr_k = lr * min(1, (k + 1) / warmup_steps); 0 is none
            grad_clip:        Total gradient norm the trainable parameters are clipped to before each step; None is no clipping
            ema_decay:        Maximum decay of an EMA of the trainable weights, which evaluation and the checkpoint's
                              state_dict use; None keeps no EMA
            fixed_val_draws:  Evaluation draws its noise and timesteps from a generator seeded at random_seed at the start of
                              each evaluation, so every evaluation sees the same draws; the caller keeps the loader unshuffled
        """
        # -------- Cfg --------
        self.model = model
        self.optimizer = optimizer
        self.noise_scheduler = noise_scheduler
        self.device = device
        self.epochs = epochs
        self.lr = lr
        self.use_amp = torch.cuda.is_available() and self.device.type == 'cuda'
        self.checkpoint_freq = checkpoint_freq
        self.eval_freq = eval_freq
        self.patience = patience   # stop after this many epochs without a new best eval loss
        self.logdir = logdir
        self.domain_converter = domain_converter
        self.sr = domain_converter.sr
        self.run_header = run_header
        self.src_trgt_dist_cond = src_trgt_dist_cond
        self.loss_weighting = loss_weighting
        self.c50_loss = c50_loss
        self.edc_loss = edc_loss
        # Setup Accelerator for DDP/AMP
        self.accelerator = accelerator

        # -------- Training recipe --------
        self.trainable_params = model.get_model_params()   # the same Parameter objects after accelerator.prepare
        self.grad_clip = grad_clip
        self.fixed_val_draws = fixed_val_draws
        self.random_seed = random_seed
        self.step = 0                                       # optimizer steps taken
        # Built on the raw optimizer and stepped here after each optimizer step, not through the accelerator
        self.lr_scheduler = LambdaLR(optimizer, lambda k: min(1.0, (k + 1) / warmup_steps)) if warmup_steps else None
        # Decay at the k-th update: 0 at k = 0, then min((1 + k) / (10 + k), ema_decay)
        self.ema = EMAModel(self.trainable_params, decay=ema_decay, use_ema_warmup=False) if ema_decay else None
        self.scaler = None

        # -------- Starting state: a new run's, or a saved run's best epoch (restore) --------
        self.start_epoch = 0
        self.losses_per_epoch = {'train_loss': [], 'train_norm_loss': [], 'eval_loss': [], 'eval_norm_loss': []}
        self.best_loss = float('inf')
        self.best_model_dict = None
        self.scaler_state = None                            # loaded into the scaler train creates


    def train(self, train_dataloader: DataLoader, eval_dataloader: DataLoader = None):
        """
        Train the diffusion model with optional evaluation.
        """
        # ============= train setup =============
        self.model.train()
        self.scaler = GradScaler() if self.use_amp else None
        if self.scaler_state is not None:
            self.scaler.load_state_dict(self.scaler_state)
        losses_per_epoch = self.losses_per_epoch
        cur_epoch_losses = {'train_loss': 0, 'train_norm_loss': 0,'eval_loss': 0,'eval_norm_loss': 0}
        best_loss = self.best_loss
        train_start_time = time.time()
        best_model_dict = self.best_model_dict
        self.train_dataloader_len = len(train_dataloader)
        self.eval_dataloader_len = len(eval_dataloader)

        # ============= Prepare with accelerator =============
        self.model, self.optimizer, train_dataloader, eval_dataloader = self.accelerator.prepare(
            self.model, self.optimizer, train_dataloader, eval_dataloader)

        if self.accelerator.is_main_process:
            self._log_run_header(train_dataloader, eval_dataloader)

        # ============= Start Epoch loop =============
        for epoch in range(self.start_epoch, self.epochs):
            # Advance EpochSubsetSampler seed so each epoch draws a different random subset
            if hasattr(train_dataloader.sampler, 'set_epoch'):
                train_dataloader.sampler.set_epoch(epoch)

            # ---------- TRAINING ----------
            cur_epoch_losses['train_loss'], cur_epoch_losses['train_norm_loss'] = self._training_epoch(train_dataloader, epoch)

            # ---------- EVALUATION ----------
            cur_epoch_losses['eval_loss'], cur_epoch_losses['eval_norm_loss']= self._evaluation_epoch(eval_dataloader, epoch)

            # ---------- EPOCH WRAP-UP ----------
            if self.accelerator.is_main_process:
                best_loss, best_model_dict, losses_per_epoch = self._epoch_wrapup(
                    epoch, cur_epoch_losses, best_loss, losses_per_epoch,
                    train_start_time, best_model_dict, lr=self.optimizer.param_groups[0]['lr'])

            # ---------- EARLY STOPPING ----------
            if self._should_stop_early(epoch, best_model_dict):
                break

        # ============= Training's finish =============
        # save Best model
        if self.accelerator.is_main_process:
            torch.save(best_model_dict, os.path.join(self.logdir, f'model_best.pth.tar'))
            
            # save metrics plots
            self._plot_all_metrics(losses_per_epoch)

            # final log
            total_elapsed_time = datetime.timedelta(seconds=int(time.time() - train_start_time))
            final_msg = (f"###########\nTraining finished after {total_elapsed_time}. "
                         f"Best model at epoch {best_model_dict['epoch']}, eval loss {best_loss:.4f}\n###########")
            logging.info(final_msg)
            print(final_msg)

    def restore(self, checkpoint):
        """
        Continue a saved run from its best epoch as if it had never stopped: the raw weights into the model, the EMA's
        weights and step counter, the optimizer, the warmup's position, the gradient scaler, the epoch counter, the history
        and the best so far, whose checkpoint is the saved one until an epoch beats it. Called before train.

        Args:
            checkpoint: the saved run's model_best.pth.tar, its history cut at its best epoch (utils.run_train_utils.load_parent_checkpoint)
        """
        model, step = self.model, checkpoint['step']
        if (checkpoint['scaler'] is None) == self.use_amp:
            raise ValueError(f"the checkpoint {'lacks' if self.use_amp else 'holds'} a gradient scaler state, and this run "
                             f"{'uses' if self.use_amp else 'does not use'} mixed precision")

        # ---------- Weights: the raw ones trained on, the frozen ones from state_dict; the EMA from state_dict ----------
        model.load_state_dict({**checkpoint['state_dict'], **checkpoint.get('raw_state_dict', {})})
        if self.ema is not None:
            names  = {id(p): name for name, p in model.named_parameters()}
            shadow = [checkpoint['state_dict'][names[id(p)]].to(p.device, p.dtype) for p in self.trainable_params]
            self.ema.load_state_dict({'optimization_step': step, 'shadow_params': shadow})

        # ---------- Optimizer, step count, warmup position ----------
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        self._check_optimizer_state()
        self.step = step
        if self.lr_scheduler is not None:
            self.lr_scheduler.last_epoch = step             # stepped once per optimizer step

        # ---------- Epochs, history, best so far, scaler ----------
        self.start_epoch      = checkpoint['epoch']
        self.losses_per_epoch = checkpoint['losses_per_epoch']
        self.best_loss        = self.losses_per_epoch['eval_loss'][-1]
        self.best_model_dict  = checkpoint                  # its losses_per_epoch is the live history above
        self.scaler_state     = checkpoint['scaler']

    def _check_optimizer_state(self):
        """Raise unless every loaded optimizer state tensor has its parameter's shape; the load itself maps the states
        to the parameters by position and checks only their count."""
        for i, p in enumerate(self.trainable_params):
            for key, value in self.optimizer.state[p].items():
                if torch.is_tensor(value) and value.ndim and value.shape != p.shape:
                    raise ValueError(f'optimizer state {key} of parameter {i} has shape {tuple(value.shape)}, '
                                     f'the parameter {tuple(p.shape)}')

    def _log_run_header(self, train_dataloader, eval_dataloader):
        _P = "          "
        logging.info(
            f"*** Start RIR-GEN Diffusion Training ***\n"
            f"{self.run_header}\n"
            f"{_P}[Accelerator] Distributed: {self.accelerator.distributed_type != 'NO'} | Processes: {self.accelerator.num_processes} | Device: {self.accelerator.device}\n"
            f"{_P}[Sizes]       Train: {len(train_dataloader.dataset)} ({len(train_dataloader)} batches) | Val: {len(eval_dataloader.dataset)}\n\n"
        )

    def _training_epoch(self, train_dataloader, epoch):
        """Complete training epoch"""
        self.model.train()
        epoch_loss = 0.0
        epoch_norm_loss = 0.0
        progress_bar = tqdm(train_dataloader, desc=f"Epoch {epoch+1}/{self.epochs} [Train]")

        for step, batch in enumerate(progress_bar):
            loss_value, norm_loss_value = self._forward_step(batch, training=True)
            self._assert_finite_loss(loss_value, epoch, step, batch)
            if self.accelerator.is_main_process:
                epoch_loss      += loss_value
                epoch_norm_loss += norm_loss_value

        return epoch_loss, epoch_norm_loss

    def _assert_finite_loss(self, loss_value, epoch, step, batch):
        """Stop the run on a non-finite loss, which no later epoch can recover from."""
        if math.isfinite(loss_value):
            return
        msg = (f"Loss is {loss_value} at epoch {epoch+1}, step {step+1}. "
               f"Batch peak |rir| {batch['rir'].abs().amax().item():.3g}, "
               f"scenes {sorted(set(batch['scene']))[:4]}. "
               f"Values above 65504 overflow the mixed-precision forward pass.")
        logging.error(msg)
        raise RuntimeError(msg)

    def _evaluation_epoch(self, eval_dataloader, epoch):
        """Complete evaluation epoch, with the EMA weights when the run keeps an EMA"""
        if (epoch + 1) % self.eval_freq == 0:
            epoch_loss = 0.0
            epoch_norm_loss = 0.0
            self.model.eval()
            progress_bar = tqdm(eval_dataloader, desc=f"Epoch {epoch+1}/{self.epochs} [Eval]")
            generator = torch.Generator(device=self.device).manual_seed(self.random_seed) if self.fixed_val_draws else None

            with torch.no_grad(), self._ema_weights():
                for batch in progress_bar:
                    loss_value, norm_loss_value = self._forward_step(batch, training=False, generator=generator)
                    if self.accelerator.is_main_process:
                        epoch_loss      += loss_value
                        epoch_norm_loss += norm_loss_value
        else:
            epoch_loss = epoch_norm_loss = None

        return epoch_loss, epoch_norm_loss

    @contextlib.contextmanager
    def _ema_weights(self):
        """Inside the block the trainable parameters hold the EMA weights; the raw weights return on exit. A no-op without an EMA."""
        if self.ema is None:
            yield
            return
        self.ema.store(self.trainable_params)
        self.ema.copy_to(self.trainable_params)
        try:
            yield
        finally:
            self.ema.restore(self.trainable_params)

    def _compute_loss(self, model_output, noise, batch, noisy_rirs, timesteps, x0):
        """The training objective: the noise loss, plus whichever of the clarity and decay-curve
        terms are configured.

        Args:
            model_output: The UNet's estimate of the noise or the velocity [batch, C, H, W]
            noise:        The noise that was added, same shape as model_output
            batch:        The collated batch
            noisy_rirs:   The model input the estimate was made from, same shape as model_output
            timesteps:    Diffusion timestep per sample [batch]
            x0:           The clean model signal the noise was added to, same shape as model_output

        Returns:
            The scalar the backward pass runs on.
        """
        loss = self._noise_loss(model_output, noise, batch, x0, timesteps)
        if self.c50_loss is not None:
            loss = loss + self.c50_loss['weight'] * self._c50_term(model_output, noisy_rirs, timesteps, batch)
        if self.edc_loss is not None:
            loss = loss + self.edc_loss['weight'] * self._edc_term(model_output, noisy_rirs, timesteps, batch)
        return loss

    def _denoised_waveforms(self, model_output, noisy_rirs, timesteps, batch):
        """The waveform the model's estimate implies and the batch's own, at their natural decay.

        The prediction is the clean model signal x0_hat the estimate implies, in the form the scheduler's
        prediction_type names, converted back to a natural waveform by the run's DomainConverter:

            epsilon:       x0_hat = (x_t - sqrt(1 - a_t) * eps_hat) / sqrt(a_t)
            v_prediction:  x0_hat = sqrt(a_t) * x_t - sqrt(1 - a_t) * v_hat

        The reference is the batch's own waveform.

        Args:
            model_output: The UNet's estimate of the noise or the velocity [batch, C, F, T]
            noisy_rirs:   The model input the estimate was made from, same shape as model_output
            timesteps:    Diffusion timestep per sample [batch]
            batch:        The collated batch, supplying 'rir' and, when scaling, 'rt60'

        Returns:
            (predicted, reference, alphas): the two waveforms [batch, time] and the scheduler's
            cumulative signal coefficient at each sample's timestep [batch].
        """
        device = model_output.device
        alphas = self.noise_scheduler.alphas_cumprod.to(device)[timesteps]         # [batch]

        signal, noise = alphas.view(-1, 1, 1, 1).sqrt(), (1 - alphas).view(-1, 1, 1, 1).sqrt()
        prediction_type = self.noise_scheduler.config.prediction_type
        if prediction_type == 'epsilon':
            denoised = (noisy_rirs.float() - noise * model_output.float()) / signal
        elif prediction_type == 'v_prediction':
            denoised = signal * noisy_rirs.float() - noise * model_output.float()
        else:
            raise ValueError(f"No clean-signal reconstruction for prediction_type '{prediction_type}'")
        predicted = self.domain_converter.model_to_waveform(denoised, rt60=batch.get('rt60'))   # [batch, time]
        reference = batch['rir'].to(device).float()                                              # [batch, time]

        return predicted, reference, alphas

    def _timestep_weight(self, alphas, min_snr_gamma, snr_power, keep):
        """The acoustic terms' per-sample weight from its timestep:

            w(t) = min(SNR(t), min_snr_gamma) ^ snr_power,    SNR(t) = a_t / (1 - a_t)

        A higher timestep has a lower SNR and so a lower weight.
        snr_power flattens that decline: 1.0 is the full SNR, below it the high timesteps keep more of their weight.
        """
        return (alphas / (1 - alphas)).clamp(max=min_snr_gamma).pow(snr_power)[keep]

    def _c50_term(self, noise_pred, noisy_rirs, timesteps, batch):
        """Mean absolute clarity error between the predicted and the reference RIR, in dB.

        Args:
            noise_pred: Predicted noise [batch, 1, 1, time] or [batch, 2, freq, frame]
            noisy_rirs: The model input the prediction was made from, same shape as noise_pred
            timesteps:  Diffusion timestep per sample [batch]
            batch:      The collated batch, supplying 'rir' and, when scaling, 'rt60'

        Returns:
            Weighted mean absolute clarity error in dB, a scalar. Zero when no sample in the batch
            carries a defined clarity on both sides.
        """
        predicted, reference, alphas = self._denoised_waveforms(noise_pred, noisy_rirs, timesteps, batch)

        eps = self.c50_loss['eps']
        predicted_c50, predicted_valid = batch_c50(predicted, self.sr, eps=eps)
        reference_c50, reference_valid = batch_c50(reference, self.sr, eps=eps)

        keep = predicted_valid & reference_valid
        if not bool(keep.any()):
            return noise_pred.new_zeros(())

        weight = self._timestep_weight(alphas, self.c50_loss['min_snr_gamma'], self.c50_loss['snr_power'], keep)
        error  = (predicted_c50 - reference_c50).abs()[keep]
        return (weight * error).sum() / weight.sum()

    def _edc_term(self, noise_pred, noisy_rirs, timesteps, batch):
        """Squared error between the predicted and the reference energy decay curve.

        Both curves start at their own signal's peak and are normalised by the energy of the window
        they share, so the term reads decay shape alone and carries no absolute gain. The error is
        in dB^2 or dimensionless according to the configured form.

        Args:
            noise_pred: Predicted noise [batch, 1, 1, time] or [batch, 2, freq, frame]
            noisy_rirs: The model input the prediction was made from, same shape as noise_pred
            timesteps:  Diffusion timestep per sample [batch]
            batch:      The collated batch, supplying 'rir' and, when scaling, 'rt60'

        Returns:
            Weighted mean squared decay-curve error, a scalar. Zero when no sample in the batch
            carries a long enough shared window on both sides.
        """
        predicted, reference, alphas = self._denoised_waveforms(noise_pred, noisy_rirs, timesteps, batch)

        error, keep = batch_edc_error(predicted, reference, self.sr, form=self.edc_loss['form'],
                                      floor_db=self.edc_loss.get('floor_db'),
                                      min_post_peak_ms=self.edc_loss['min_post_peak_ms'],
                                      energy_floor=self.edc_loss['energy_floor'])
        if not bool(keep.any()):
            return noise_pred.new_zeros(())

        weight = self._timestep_weight(alphas, self.edc_loss['min_snr_gamma'], self.edc_loss['snr_power'], keep)
        return (weight * error[keep]).sum() / weight.sum()

    def _noise_loss(self, model_output, noise, batch, x0, timesteps):
        """Error between the UNet's output and its target, optionally weighted by a per-sample RIR decay mask.

        The target is what the scheduler's prediction_type names: the added noise under 'epsilon', the velocity
        under 'v_prediction':

            v = sqrt(a_t) * noise - sqrt(1 - a_t) * x0

        Args:
            model_output: The UNet's estimate [B, C, H, W]
            noise:        The noise that was added, same shape
            batch:        The collated batch, supplying 'rt60' for rt60_binary
            x0:           The clean model signal the noise was added to, same shape
            timesteps:    Diffusion timestep per sample [B]
        """
        prediction_type = self.noise_scheduler.config.prediction_type
        if prediction_type == 'epsilon':
            target = noise
        elif prediction_type == 'v_prediction':
            target = self.noise_scheduler.get_velocity(x0, noise, timesteps)
        else:
            raise ValueError(f"No training target for prediction_type '{prediction_type}'")

        if self.loss_weighting is None or self.loss_weighting['method'] == 'none':
            return F.mse_loss(model_output, target)

        if self.loss_weighting['method'] == 'rt60_binary':
            rt60 = batch['rt60'].to(target.device)                         # [B]
            alpha = abs(self.loss_weighting['db_threshold']) / 60.0
            T = target.shape[-1]                                           # positions on the last axis
            # Positions per second along the last axis: samples on waveform, STFT frames on spectrogram
            rate = self.domain_converter.positions_per_second
            t = torch.arange(T, device=target.device) / rate              # [T] seconds
            cutoff = (rt60 * alpha).clamp(max=T / rate)                   # [B]
            mask = (t.unsqueeze(0) < cutoff.unsqueeze(1)).float()         # [B, T]
            mask = mask[:, None, None, :]                                  # [B, 1, 1, T] broadcast over C, F
            sq_err = (model_output - target) ** 2
            return (mask * sq_err).sum() / mask.expand_as(sq_err).sum()

        raise ValueError(f"Unknown loss_weighting method: '{self.loss_weighting['method']}'")

    def _forward_step(self, batch, training=True, generator=None):
        """Common forward step for training and evaluation. Noise and timesteps come from generator when given, from the
        global random state otherwise.

        batch is a dict produced by scale_collate_fn with keys:
            'rir'         — [B, T] natural waveform
            'room_dim'    — [B, 3]
            'mic_loc'     — [B, 3]
            'speaker_loc' — [B, 3]
            'rt60'        — [B]         (when use_rt60_condition=True)
            'dist'        — [B]         (when src_trgt_dist_cond=True; mic–speaker Euclidean distance)
            'images'      — [B, N, 3, H, W]  (SoundSpaces only, optional)
        """
        # ---- prepare the diffusion input ----
        rir = self.domain_converter.waveform_to_model(batch['rir'].to(self.device),
                                                      rt60=batch.get('rt60'))  # [B, 1, 1, T], [B, 2, F, T] or [B, C, 1, T′]

        # ---- build scalar conditioning ----
        condition = build_condition_tensor(batch, self.device, self.src_trgt_dist_cond)

        # ---- optional images ----
        images = batch['images'].to(self.device) if 'images' in batch else None

        noise     = torch.randn(rir.shape, generator=generator, device=rir.device, dtype=rir.dtype)
        timesteps = torch.randint(0, self.noise_scheduler.num_train_timesteps,
                                  (rir.shape[0],), generator=generator, device=self.device).long()

        noisy_rirs = self.noise_scheduler.add_noise(rir, noise, timesteps)

        if training:
            self.optimizer.zero_grad()

        # ---- forward + loss ----
        if self.use_amp:
            with autocast("cuda"):
                model_output = self.model(noisy_rirs, timesteps, condition, images=images)["sample"]
                loss = self._compute_loss(model_output, noise, batch, noisy_rirs, timesteps, rir)
        else:
            model_output = self.model(noisy_rirs, timesteps, condition, images=images)["sample"]
            loss = self._compute_loss(model_output, noise, batch, noisy_rirs, timesteps, rir)
        if training:
            self._optimizer_step(loss)

        loss_value      = self.accelerator.gather_for_metrics(loss.detach()).mean().item()
        norm_loss_value = self.calculate_norm_loss(noisy_rirs, loss).mean().item()

        return loss_value, norm_loss_value

    def _optimizer_step(self, loss):
        """Backward pass and one optimizer step: gradients unscaled and clipped to grad_clip's total norm when set, then
        the warmup schedule and the EMA advance by one step."""
        if self.scaler is not None:
            self.scaler.scale(loss).backward()
            if self.grad_clip is not None:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.trainable_params, self.grad_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            loss.backward()
            if self.grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(self.trainable_params, self.grad_clip)
            self.optimizer.step()

        self.step += 1
        if self.lr_scheduler is not None:
            self.lr_scheduler.step()
        if self.ema is not None:
            self.ema.step(self.trainable_params)

    def calculate_norm_loss(self, noisy_rirs, loss):
        """
        Calculate the normalized loss between the predicted noise and the true noise.
        For display alone (not used for model training)
        """
        B = noisy_rirs.shape[0]
        norm_factor = noisy_rirs.view(B, -1).std(dim=1, keepdim=True).view(B, 1, 1, 1)

        norm_loss = loss.detach() / (norm_factor ** 2)
        norm_loss_value = self.accelerator.gather_for_metrics(norm_loss.detach())
        return norm_loss_value

    def _plot_all_metrics(self, losses_per_epoch):
        plots_dir = os.path.join(self.logdir, 'plots')
        save_metric(losses_per_epoch['train_loss'], 'log-train-loss', plots_dir, apply_log=True)
        save_metric(losses_per_epoch['train_loss'], 'train-loss', plots_dir, apply_log=False)
        save_metric(losses_per_epoch['train_norm_loss'], 'log-train-norm-loss', plots_dir, apply_log=True)
        save_metric(losses_per_epoch['train_norm_loss'], 'train-norm-loss', plots_dir, apply_log=False)

        save_metric(losses_per_epoch['eval_loss'], 'log-eval-loss', plots_dir, apply_log=True)
        save_metric(losses_per_epoch['eval_loss'], 'eval-loss', plots_dir, apply_log=False)
        save_metric(losses_per_epoch['eval_norm_loss'], 'log-eval-norm-loss', plots_dir, apply_log=True)
        save_metric(losses_per_epoch['eval_norm_loss'], 'eval-norm-loss', plots_dir, apply_log=False)

    def _should_stop_early(self, epoch, best_model_dict):
        """
        Stop training once the eval loss has gone `patience` consecutive epochs without improving.

        All processes reduce the same flag so they leave the epoch loop together.
        """
        stop = False
        if self.accelerator.is_main_process and self.patience and best_model_dict is not None:
            epochs_since_best = epoch + 1 - best_model_dict['epoch']
            stop = epochs_since_best >= self.patience
            if stop:
                msg = (f"Stopping early after {epoch + 1} epochs: {epochs_since_best} without a new "
                       f"best eval loss (patience {self.patience}), best at epoch {best_model_dict['epoch']}.")
                logging.info(msg)
                print(msg)

        flag = torch.tensor([int(stop)], device=self.accelerator.device)
        return bool(self.accelerator.reduce(flag, reduction='max').item())

    def _epoch_wrapup(self, epoch, cur_epoch_losses, best_loss, losses_per_epoch,
                     train_start_time, best_model_dict, lr):
        """
        Wrap up the epoch, check for best model, save checkpoints, and log metrics.
        """
        # Calculate average losses
        avg_train_loss = cur_epoch_losses['train_loss'] / self.train_dataloader_len
        avg_train_norm_loss = cur_epoch_losses['train_norm_loss'] / self.train_dataloader_len
        avg_eval_loss = cur_epoch_losses['eval_loss'] / self.eval_dataloader_len if cur_epoch_losses['eval_loss'] is not None else None
        avg_eval_norm_loss = cur_epoch_losses['eval_norm_loss'] / self.eval_dataloader_len if cur_epoch_losses['eval_norm_loss'] is not None else None
        
        # Append to epoch histories
        losses_per_epoch['train_loss'].append(avg_train_loss)
        losses_per_epoch['train_norm_loss'].append(avg_train_norm_loss)
        losses_per_epoch['eval_loss'].append(avg_eval_loss)
        losses_per_epoch['eval_norm_loss'].append(avg_eval_norm_loss)

        # Check for best model 
        if avg_eval_loss is not None and avg_eval_loss < best_loss:
            # Save the new best model
            best_loss = avg_eval_loss
            model_unwrapped = self.accelerator.unwrap_model(self.model)
            with self._ema_weights():
                state_dict = cpu_copy(model_unwrapped.state_dict())   # the EMA weights when the run keeps an EMA
            best_model_dict = {
                'epoch': epoch + 1,
                'use_cond_encoder': model_unwrapped.use_cond_encoder,
                'model_nParams': model_unwrapped.count_parameters(),
                'model_config': model_unwrapped.config,
                'state_dict': state_dict,                             # what inference loads
                'optimizer': cpu_copy(self.optimizer.state_dict()),
                'scaler': cpu_copy(self.scaler.state_dict()) if self.scaler is not None else None,
                'step': self.step,
                'losses_per_epoch': losses_per_epoch   # live: the saved file carries the history up to the last epoch
            }
            if self.ema is not None:   # the trainable weights alone; the frozen ones are in state_dict
                trainable = {name for name, p in model_unwrapped.named_parameters() if p.requires_grad}
                best_model_dict['raw_state_dict'] = cpu_copy(
                    {name: t for name, t in model_unwrapped.state_dict().items() if name in trainable})

        # Save best model every checkpoint_freq epochs
        if min(epoch, self.checkpoint_freq) > 0 and epoch % self.checkpoint_freq == 0:
            torch.save(best_model_dict, os.path.join(self.logdir, f'model_best.pth.tar'))

        # Log epoch results
        total_elapsed_time = datetime.timedelta(seconds=int(time.time() - train_start_time))
        eval_loss_str = f"{avg_eval_loss:.4f}" if avg_eval_loss is not None else "N/A"
        logging.info(f"[Epoch {epoch+1}] Elapsed: {str(total_elapsed_time)}\n"
                    f"         Train Loss: {avg_train_loss:.4f} | Eval Loss: {eval_loss_str} | LR: {lr:.2e}")

        return best_loss, best_model_dict, losses_per_epoch


def cpu_copy(state):
    """A copy of a nested state (dicts, lists, tuples, tensors) with every tensor detached and copied to the CPU.

    state_dict() returns references to the live tensors, which later optimizer steps overwrite; this copy keeps the
    values of the moment it is taken.
    """
    if torch.is_tensor(state):
        return state.detach().to('cpu', copy=True)
    if isinstance(state, dict):
        return {key: cpu_copy(value) for key, value in state.items()}
    if isinstance(state, (list, tuple)):
        return type(state)(cpu_copy(value) for value in state)
    return state