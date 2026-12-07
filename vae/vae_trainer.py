"""
The VAE's training loop, one process on one GPU, no autocast: AdamW under a linear warmup → constant → linear decay to 0,
a pass over the whole validation set every epoch decoding μ, and selection of the epoch with the lowest validation
reconstruction (the three terms, KL excluded).

A run writes into its `not_completed/<id>/` (vae_handler.create_run):
- model.pt: the selected weights; checkpoint_last.pt every epoch (weights, optimiser, epoch, best so far, history), which
  --resume continues from; checkpoint_decay_start.pt as the decay begins
- train.log: the run's header and one line per epoch; history.csv; curves/<term>.png, training against validation, in
  natural log
- first_steps.csv: each step's terms and pre-clip gradient norm, for the first NORM_LOG_STEPS steps
- grad_shares.csv: each weighted term's share of the decoder gradient on a fixed batch of validation RIRs
On completion the selected weights' latent statistics and both hashes go into vae_config.json, and the run moves to
`outputs/vae/<id>/` (vae_handler.complete_run).

A run started by --extend begins with its parent's history.csv, first_steps.csv and grad_shares.csv up to the parent's
pre-decay epoch, the parent's train.log as parent_train.log, and that epoch's state as checkpoint_last.pt, which resume()
continues from (vae_handler.create_extension); its epochs keep the parent's numbering.
"""

import contextlib
import csv
import itertools
import logging
import math
import os
import signal
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from utils.misc import save_metric
from vae.rir_vae import normalise
from vae.vae_data import RedrawSampler, collate_rirs
from vae.vae_handler import check_precision, complete_run, decay_start_epoch

TERMS          = ('wave', 'spec', 'band', 'rec', 'kl')  # per-RIR quantities averaged per pass; rec = the weighted three
NORM_LOG_STEPS = 1000       # steps whose pre-clip gradient norm is written one by one
SHARE_STEP     = 200        # gradient shares after this many steps of epoch 0, then after every SHARE_EVERY epochs
SHARE_EVERY    = 10
PROBE_SIZE     = 64         # fixed validation RIRs of the gradient shares and the branch RMS


# =============================================================================
# Schedule
# =============================================================================

def learning_rate(step: int, train_cfg: dict, steps_per_epoch: int) -> float:
    """
    The learning rate at global step `step`, counted from 0: a linear warmup to the peak over warmup_steps, constant after
    it, and once `epochs` is set a linear decay to 0 from the decay-start epoch's first step to the run's end.
    """
    scale = min(1.0, (step + 1) / train_cfg['warmup_steps'])
    decay_from = decay_start_epoch(train_cfg)
    if decay_from is not None:
        start, end = decay_from * steps_per_epoch, train_cfg['epochs'] * steps_per_epoch
        scale = min(scale, (end - step) / (end - start))
    return train_cfg['lr'] * scale


# =============================================================================
# Running sums and output files
# =============================================================================

def accumulate(sums: dict, terms: dict):
    """Add a batch's per-RIR terms [B] to running fp64 sums, the RIR count under 'n'."""
    for k in TERMS:
        sums[k] = sums.get(k, 0) + terms[k].double().sum()
    sums['n'] = sums.get('n', 0) + len(terms['wave'])


def means(sums: dict) -> dict:
    return {k: (sums[k] / sums['n']).item() for k in TERMS}


def run_logger(run_dir: Path) -> logging.Logger:
    """A logger writing to run_dir/train.log, appended to on resume, and to stdout."""
    log = logging.getLogger('vae_train')
    log.setLevel(logging.INFO)
    log.propagate = False
    log.handlers.clear()
    fmt = logging.Formatter('%(asctime)s  %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
    for handler in (logging.FileHandler(run_dir / 'train.log'), logging.StreamHandler(sys.stdout)):
        handler.setFormatter(fmt)
        log.addHandler(handler)
    return log


@contextlib.contextmanager
def deferred_interrupt():
    """Hold Ctrl-C (SIGINT) until the block ends, then raise KeyboardInterrupt if it came."""
    received = []
    previous = signal.signal(signal.SIGINT, lambda signum, frame: received.append(signum))
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous)
    if received:
        raise KeyboardInterrupt


def atomic_save(obj, path: Path):
    """torch.save to a temporary file renamed over `path`, so an interrupted write leaves the previous file whole."""
    tmp = path.with_suffix('.tmp')
    torch.save(obj, tmp)
    os.replace(tmp, path)


def append_csv(path: Path, row: dict):
    """Append one row to a CSV, writing the header with the first row."""
    new = not path.exists()
    with open(path, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if new:
            writer.writeheader()
        writer.writerow(row)


# =============================================================================
# Trainer
# =============================================================================

class VAETrainer:
    """
    Trains one VAE in its run directory, from initialisation or, after resume(), from the run's last checkpoint.

    Args:
        model:    the network (vae_handler.build_vae)
        loss_fn:  the loss (vae_handler.build_loss)
        cfg:      the run's configuration, as its vae_config.json holds it
        run_dir:  not_completed/<id>/
        vae_data: the pool and the diffusion split's sets (vae_data.build_vae_data)
    """

    def __init__(self, model, loss_fn, cfg: dict, run_dir: Path, vae_data):
        check_precision(cfg['training']['precision'])
        if not torch.cuda.is_available():
            raise RuntimeError('the VAE trains on one GPU, and none is visible')
        self.device, self.cfg, self.tcfg = torch.device('cuda'), cfg, cfg['training']
        self.run_dir, self.data = Path(run_dir), vae_data
        self.model, self.loss_fn = model.to(self.device), loss_fn.to(self.device)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.tcfg['lr'], betas=tuple(self.tcfg['betas']),
                                           weight_decay=self.tcfg['weight_decay'])
        self.clip = self.tcfg['grad_clip'] or math.inf

        # ---------- Data ----------
        self.sampler = RedrawSampler(vae_data.pool, cfg['data'])
        self.train_loader = self._loader(vae_data.pool, self.sampler)
        self.val_loader = self._loader(vae_data.val)
        self.steps_per_epoch = self._n_batches(self.train_loader)
        self.probe = self._probe_batch()                                                    # [PROBE_SIZE, N]

        # ---------- Run state ----------
        self.log = run_logger(self.run_dir)
        self.history, self.best, self.start_epoch = [], None, 0

    def resume(self):
        """
        Continue from checkpoint_last.pt: weights, optimiser, history and best so far; training restarts at the next epoch,
        with that epoch's draw. Raises if the run's end comes before that epoch, or if the decay would start before it
        under an end the checkpoint was not trained towards.
        """
        ckpt = torch.load(self.run_dir / 'checkpoint_last.pt', map_location=self.device, weights_only=True)
        self.model.load_state_dict(ckpt['model'])
        self.optimizer.load_state_dict(ckpt['optimizer'])
        self.history, self.best, self.start_epoch = ckpt['history'], ckpt['best'], ckpt['epoch'] + 1
        epochs, decay_from = self.tcfg['epochs'], decay_start_epoch(self.tcfg)
        if epochs is not None and epochs < self.start_epoch:
            raise ValueError(f'epochs {epochs} ends before the resumed epoch {self.start_epoch}')
        if decay_from is not None and decay_from < self.start_epoch and ckpt['epochs'] != epochs:
            lowest = math.ceil(self.start_epoch / (1 - self.tcfg['decay_share']))
            raise ValueError(f'with epochs {epochs} the decay starts at epoch {decay_from}, before the resumed epoch '
                             f'{self.start_epoch}; the lowest end that starts it there is {lowest}')

    # ---------- Run ----------

    def train(self):
        """
        Train from start_epoch to the run's end, then complete the run. An open-ended run trains until stopped (Ctrl-C),
        which keeps checkpoint_last.pt for --resume.

        Returns:
            the completed run's directory, or None when stopped
        """
        self._log_start()
        epoch = self.start_epoch
        try:
            while self.tcfg['epochs'] is None or epoch < self.tcfg['epochs']:
                self._run_epoch(epoch)
                epoch += 1
        except KeyboardInterrupt:
            saved = f'checkpoint_last.pt holds epoch {self.history[-1]["epoch"]}' if self.history else 'no epoch finished'
            self.log.info(f'stopped; {saved}. Continue with --resume {self.run_dir.name} --epochs <total>')
            return None
        return self._complete()

    def _run_epoch(self, epoch: int):
        """One epoch: the decay-start checkpoint as the decay begins, training on the epoch's draw, validation, gradient
        shares every SHARE_EVERY epochs, then the epoch's record."""
        if epoch == decay_start_epoch(self.tcfg):
            atomic_save(self._checkpoint(epoch - 1), self.run_dir / 'checkpoint_decay_start.pt')
        started = time.time()
        torch.cuda.reset_peak_memory_stats(self.device)
        self.sampler.set_epoch(epoch)
        train = self._training_epoch(epoch)
        val = self._validation_epoch(epoch)
        if (epoch + 1) % SHARE_EVERY == 0:
            self._gradient_shares(epoch, (epoch + 1) * self.steps_per_epoch)
        with deferred_interrupt():                       # a stop waits until every file of the epoch is written
            self._epoch_wrapup(epoch, train, val, time.time() - started)

    # ---------- Training and validation ----------

    def _training_epoch(self, epoch: int) -> dict:
        """Train on the epoch's draw; returns the mean terms, the pre-clip gradient norm's p50 and p99, the share of steps
        clipped and the last step's learning rate."""
        self.model.train()
        sums, norms, first = {}, [], epoch * self.steps_per_epoch
        for i, rir in enumerate(self._batches(self.train_loader, f'epoch {epoch} train')):
            step = first + i
            lr = learning_rate(step, self.tcfg, self.steps_per_epoch)
            terms, norm = self._step(rir.to(self.device, non_blocking=True), lr, epoch, step)
            accumulate(sums, terms)
            norms.append(norm)
            if step < NORM_LOG_STEPS:
                append_csv(self.run_dir / 'first_steps.csv',
                           {'step': step, 'lr': lr, **{k: terms[k].mean().item() for k in TERMS}, 'grad_norm': norm})
            if epoch == 0 and i + 1 == min(SHARE_STEP, self.steps_per_epoch):
                self._gradient_shares(epoch, step + 1)
        norms = np.array(norms)
        return {**means(sums), 'lr': lr, 'gnorm_p50': float(np.percentile(norms, 50)),
                'gnorm_p99': float(np.percentile(norms, 99)), 'clipped': float((norms > self.clip).mean())}

    def _step(self, rir: torch.Tensor, lr: float, epoch: int, step: int) -> tuple:
        """One optimiser step on a batch [B, N]; returns the detached terms per RIR and the pre-clip gradient norm."""
        for group in self.optimizer.param_groups:
            group['lr'] = lr
        x = normalise(rir)                                                                  # [B, N]
        mu, logvar = self.model.encode(x)                                                   # [B, C, T′] each
        y = self.model.decode(mu + (0.5 * logvar).exp() * torch.randn_like(mu))             # [B, N]
        loss, terms = self.loss_fn(x, y, mu, logvar)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip).item()
        if not math.isfinite(norm):
            raise FloatingPointError(f'gradient norm {norm} at epoch {epoch}, step {step}: loss {loss.item():.4g}; '
                                     + ', '.join(f'{k} max {v.max().item():.4g}' for k, v in terms.items()))
        self.optimizer.step()
        terms['rec'] = self.loss_fn.reconstruction(terms)
        return {k: v.detach() for k, v in terms.items()}, norm

    @torch.no_grad()
    def _validation_epoch(self, epoch: int) -> dict:
        """The mean terms over the validation set, μ decoded."""
        self.model.eval()
        sums = {}
        for rir in self._batches(self.val_loader, f'epoch {epoch} validation'):
            x = normalise(rir.to(self.device, non_blocking=True))                           # [B, N]
            mu, logvar = self.model.encode(x)
            _, terms = self.loss_fn(x, self.model.decode(mu), mu, logvar)
            terms['rec'] = self.loss_fn.reconstruction(terms)
            accumulate(sums, terms)
        return means(sums)

    def _epoch_wrapup(self, epoch: int, train: dict, val: dict, seconds: float):
        """Keep the weights when validation improved; record the epoch; write the checkpoint, history, curves and log line."""
        improved = self.best is None or val['rec'] < self.best['val_rec']
        if improved:
            self.best = {'epoch': epoch, 'val_rec': val['rec']}
            atomic_save(self.model.state_dict(), self.run_dir / 'model.pt')
        record = {'epoch': epoch, 'lr': train['lr'], **{f'train_{k}': train[k] for k in TERMS},
                  **{f'val_{k}': val[k] for k in TERMS}, **{k: train[k] for k in ('gnorm_p50', 'gnorm_p99', 'clipped')},
                  **self._branch_rms(), 'peak_gb': torch.cuda.max_memory_allocated(self.device) / 2**30, 'seconds': seconds}
        self.history.append(record)
        atomic_save(self._checkpoint(epoch), self.run_dir / 'checkpoint_last.pt')
        pd.DataFrame(self.history).to_csv(self.run_dir / 'history.csv', index=False)
        for k in TERMS:
            curves = {split: [r[f'{split}_{k}'] for r in self.history] for split in ('train', 'val')}
            save_metric(curves, k, self.run_dir / 'curves', apply_log=True)
        self.log.info(self._epoch_line(record, improved))

    def _checkpoint(self, epoch: int) -> dict:
        """The state --resume continues from after `epoch`."""
        return {'model': self.model.state_dict(), 'optimizer': self.optimizer.state_dict(), 'epoch': epoch,
                'epochs': self.tcfg['epochs'], 'best': self.best, 'history': self.history}

    # ---------- Diagnostics ----------

    def _gradient_shares(self, epoch: int, step: int):
        """
        Each weighted term's share of the decoder gradient on the probe batch, μ decoded: w_k‖g_k‖ / Σ_j w_j‖g_j‖, with g_k
        the gradient of term k's batch mean on the decoder's parameters. Written to grad_shares.csv and the log.
        """
        params = list(self.model.decoder.parameters())
        grads = {k: [torch.zeros_like(p) for p in params] for k in self.loss_fn.weights}
        x_all = normalise(self.probe)                                                       # [PROBE_SIZE, N]
        for x in x_all.split(self.tcfg['batch_size']):
            with torch.no_grad():
                mu, _ = self.model.encode(x)
            terms = self.loss_fn.terms(self.loss_fn.reference(x), self.model.decode(mu))
            for j, k in enumerate(grads):
                chunk = torch.autograd.grad(terms[k].sum() / len(x_all), params, retain_graph=j < len(grads) - 1)
                for acc, g in zip(grads[k], chunk):
                    acc += g
        norms = {k: math.sqrt(sum(g.square().sum().item() for g in gs)) for k, gs in grads.items()}
        pull = {k: self.loss_fn.weights[k] * norms[k] for k in norms}
        shares = {k: v / sum(pull.values()) for k, v in pull.items()}
        append_csv(self.run_dir / 'grad_shares.csv', {'epoch': epoch, 'step': step, **{f'norm_{k}': v for k, v in norms.items()},
                                                       **{f'share_{k}': v for k, v in shares.items()}})
        self.log.info(f'decoder gradient shares at epoch {epoch}, step {step}: '
                      + ', '.join(f'{k} {shares[k]:.1%} (norm {norms[k]:.3g})' for k in shares))

    @torch.no_grad()
    def _branch_rms(self) -> dict:
        """RMS of each encoder branch's output at the merge input, on the probe batch."""
        branches = self.model.encoder.branches(normalise(self.probe))
        return {f'rms_{name}': b.square().mean().sqrt().item() for name, b in zip(('wav', 'stft'), branches)}

    # ---------- Completion ----------

    def _complete(self) -> Path:
        """Load the selected weights, measure their latent statistics and complete the run (vae_handler.complete_run)."""
        last = self.history[-1]
        self.model.load_state_dict(torch.load(self.run_dir / 'model.pt', map_location=self.device, weights_only=True))
        self.tcfg.update(selected_epoch=self.best['epoch'], selected_val_rec=self.best['val_rec'], last_epoch=last['epoch'],
                         steps_per_epoch=self.steps_per_epoch, decay_start_epoch=decay_start_epoch(self.tcfg))
        stats = self._latent_statistics()
        final = complete_run(self.run_dir, self.cfg, self.model.state_dict(), stats,
                             (self.data.pool, self.data.val, self.data.test))
        self.log.info(f'selected epoch {self.best["epoch"]} (validation rec {self.best["val_rec"]:.4g}); last epoch '
                      f'{last["epoch"]} (validation rec {last["val_rec"]:.4g}); μ over {stats["rirs"]:,} RIRs: mean '
                      f'{stats["mu_mean_global"]:.3g}, std {stats["mu_std_global"]:.3g}; completed in {final}')
        return final

    @torch.no_grad()
    def _latent_statistics(self) -> dict:
        """
        Statistics over every frame, padding included, of the diffusion split's training set: the per-channel and global
        mean and std of μ, and the mean σ² per channel.
        """
        self.model.eval()
        C, frames = self.cfg['latent']['C'], self.cfg['latent']['T_prime']
        s1, s2, sv = (torch.zeros(C, dtype=torch.float64, device=self.device) for _ in range(3))
        rirs = 0
        for rir in self._batches(self._loader(self.data.diffusion_train), 'latent statistics'):
            mu, logvar = self.model.encode(rir.to(self.device, non_blocking=True))          # [B, C, T′] each
            s1 += mu.double().sum((0, 2))
            s2 += mu.double().square().sum((0, 2))
            sv += logvar.double().exp().sum((0, 2))
            rirs += len(rir)
        n = rirs * frames
        mean, mean_global = s1 / n, s1.sum() / (C * n)
        return {'set': 'diffusion_train', 'rirs': rirs, 'frames_per_rir': frames,
                'mu_mean': mean.tolist(), 'mu_std': (s2 / n - mean.square()).clamp_min(0).sqrt().tolist(),
                'mu_mean_global': mean_global.item(),
                'mu_std_global': (s2.sum() / (C * n) - mean_global.square()).clamp_min(0).sqrt().item(),
                'sigma2_mean': (sv / n).tolist()}

    # ---------- Data ----------

    def _loader(self, dataset, sampler=None) -> DataLoader:
        """Batches of RIRs [B, N], in the sampler's order or the dataset's."""
        return DataLoader(dataset, batch_size=self.tcfg['batch_size'], sampler=sampler, num_workers=self.tcfg['workers'],
                          collate_fn=collate_rirs, pin_memory=True)

    def _n_batches(self, loader) -> int:
        """Batches in one pass: all of the loader's, or debug_batches."""
        return min(self.tcfg['debug_batches'] or len(loader), len(loader))

    def _batches(self, loader, desc: str):
        """One pass over the loader under a progress bar."""
        n = self._n_batches(loader)
        return tqdm(itertools.islice(loader, n), total=n, desc=desc, leave=False)

    def _probe_batch(self) -> torch.Tensor:
        """PROBE_SIZE validation RIRs drawn at the data seed, in validation order: [PROBE_SIZE, N] on the GPU."""
        idx = np.random.default_rng(self.cfg['data']['seed']).choice(len(self.data.val), PROBE_SIZE, replace=False)
        return collate_rirs([self.data.val[int(i)] for i in np.sort(idx)]).to(self.device)

    # ---------- Log lines ----------

    def _log_start(self):
        """The run's header: identity, sizes and schedule, then the branch RMS at initialisation, the parent and epoch an
        extension continues, or the resumed epoch."""
        identity, t = self.cfg['identity'], self.tcfg
        weights = {name: sum(p.numel() for p in getattr(self.model, name).parameters()) / 1e6 for name in ('encoder', 'decoder')}
        end = 'open-ended' if t['epochs'] is None else f'{t["epochs"]} epochs, decay from epoch {decay_start_epoch(t)}'
        self.log.info(f'{identity["id"]} ({identity["label"]}) on {torch.cuda.get_device_name(self.device)}, '
                      f'precision {t["precision"]}, in {self.run_dir}')
        self.log.info(f'encoder {weights["encoder"]:.2f}M and decoder {weights["decoder"]:.2f}M weights | '
                      f'{self.steps_per_epoch} steps of {t["batch_size"]} per epoch | validation {len(self.data.val):,} RIRs | '
                      f'{end}')
        if self.start_epoch == 0:
            self.log.info('initialisation: branch RMS ' + ', '.join(f'{k[4:]} {v:.3g}' for k, v in self._branch_rms().items()))
        elif identity['derived_from'] and len(identity['sessions']) == 1:
            self.log.info(f'continues {identity["derived_from"]} from its epoch {self.start_epoch - 1}: trains epochs '
                          f'{self.start_epoch}–{t["epochs"] - 1}; selection starts at epoch {self.best["epoch"]} '
                          f'(validation rec {self.best["val_rec"]:.4g})')
        else:
            self.log.info(f'resumed at epoch {self.start_epoch}; best so far epoch {self.best["epoch"]} '
                          f'(validation rec {self.best["val_rec"]:.4g})')

    def _epoch_line(self, r: dict, improved: bool) -> str:
        """The epoch's log line; it carries an ETA once the run has an end, from this session's last five epochs."""
        parts = [f'epoch {r["epoch"]} lr {r["lr"]:.2e}',
                 'train ' + ' '.join(f'{k} {r["train_" + k]:.4g}' for k in TERMS),
                 'val ' + ' '.join(f'{k} {r["val_" + k]:.4g}' for k in TERMS) + (' (best)' if improved else ''),
                 f'grad norm p50 {r["gnorm_p50"]:.3g} p99 {r["gnorm_p99"]:.3g} clipped {r["clipped"]:.1%}',
                 'rms ' + ' '.join(f'{k[4:]} {v:.3g}' for k, v in r.items() if k.startswith('rms_')),
                 f'{r["seconds"] / 60:.1f} min, {r["peak_gb"]:.1f} GB']
        if self.tcfg['epochs'] is not None:
            remaining = self.tcfg['epochs'] - r['epoch'] - 1
            recent = [h['seconds'] for h in self.history if h['epoch'] >= self.start_epoch][-5:]
            parts[-1] += f', ETA {remaining * np.mean(recent) / 3600:.1f} h'
        return ' | '.join(parts)
