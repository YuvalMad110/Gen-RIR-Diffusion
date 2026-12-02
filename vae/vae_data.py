"""
The VAE's data: the training pool, the diffusion split's own sets, the checks that both rebuild the configured split, the
per-epoch redraw and the train–validation gap set.

The pool is every RIR of the split's training rooms that passes the split's filters, uncapped. Epoch e trains on at most
`max_pairs_per_room` RIRs per room of it, drawn by `_subsample_rooms` (`data/soundspaces.py`) with seed base + e, so epoch 0
is the diffusion split's training set and every VAE sees the same sequence of draws. Validation, test and the latent
statistics' set are the diffusion split's own.
"""

import copy
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Sampler

from data.soundspaces import DATASET_DEFAULTS, SoundSpacesDataset, create_soundspaces_datasets, _room_keys, _subsample_rooms
from utils.io_utils import _SPLIT_ID_COLUMNS, _fingerprint, compute_split_id

SPLIT_COUNTS = {                                # split ID → RIRs per set, by VAEData field
    '2a27d99b498d': {'pool': 649_264, 'diffusion_train': 49_807, 'val': 10_071, 'test': 11_219},
}
FILTERS   = ('min_rt60', 'max_scaled_peak', 'max_void_indoor', 'max_void_outdoor', 'max_room_void', 'balance_split_by')
DRAW_RULE = ('epoch e (from 0): at most max_pairs_per_room RIRs per room of the pool, _subsample_rooms at seed + e; '
             'order: torch.randperm with a generator seeded by e')


@dataclass
class VAEData:
    """The datasets of one VAE run. Positions into `pool` index its rows."""
    pool:            SoundSpacesDataset     # every filtered RIR of the training rooms, uncapped
    diffusion_train: SoundSpacesDataset     # the diffusion split's training set: the epoch-0 draw, the latent statistics' set
    val:             SoundSpacesDataset
    test:            SoundSpacesDataset
    mapping_csv:     dict                   # _fingerprint of the mapping CSV both factory calls read


# =============================================================================
# Datasets
# =============================================================================

def build_vae_data(cfg: dict, crop: bool = True) -> VAEData:
    """
    The pool and the diffusion split's sets of a resolved VAE configuration, checked against its split (check_vae_data).

    Two factory calls, identical but for the cap: uncapped, whose training set is the pool, and at the split's cap, as every
    diffusion run makes it. Rows need an rt60 (part of the split's filters); no images load; the sample rate is the stored one.

    Args:
        cfg:  resolved configuration (vae_handler.resolve_config); reads `signal` and `data`
        crop: True gives every RIR at N samples, cropped or zero-padded; False at its native length (the evaluation's references)
    Returns:
        the checked VAEData
    """
    sig, data = cfg['signal'], cfg['data']
    mapping_csv = DATASET_DEFAULTS[data['scene_dataset']]['mapping_csv']
    started_at, t0 = datetime.now(), time.time()

    # ---------- Uncapped and capped factory calls ----------
    common = dict(scene_dataset=data['scene_dataset'], mapping_csv=mapping_csv, use_rt60=True, rir_view_type=None,
                  room_overview_type=None, sample_max_sec=sig['sample_max_sec'] if crop else None, random_seed=data['seed'])
    pool, pool_val, pool_test = create_soundspaces_datasets(max_pairs_per_room=None, **common)
    diffusion_train, val, test = create_soundspaces_datasets(max_pairs_per_room=data['max_pairs_per_room'], **common)

    # ---------- Split checks ----------
    vae_data = VAEData(pool=pool, diffusion_train=diffusion_train, val=val, test=test,
                       mapping_csv=_fingerprint(mapping_csv, started_at))
    check_vae_data(vae_data, pool_val, pool_test, cfg)
    print(f'VAE data: pool {len(pool):,}, diffusion split {len(diffusion_train):,} / {len(val):,} / {len(test):,}, '
          f'split {data["split_id"]} ({time.time() - t0:.0f} s)')
    return vae_data


def check_vae_data(vae_data: VAEData, pool_val: SoundSpacesDataset, pool_test: SoundSpacesDataset, cfg: dict):
    """
    Raise unless the two factory calls rebuild the configured split: the capped test split's hash, every set's size, the
    same rooms in each split of both calls, the epoch-0 draw equal to the diffusion training set by identity columns, and
    the configured sample rate.

    Args:
        vae_data:  the capped call's sets, the pool and the mapping CSV's fingerprint
        pool_val:  the uncapped call's validation set
        pool_test: the uncapped call's test set
        cfg:       the resolved configuration
    """
    data = cfg['data']
    split_id = data['split_id']
    if split_id not in SPLIT_COUNTS:
        raise ValueError(f'split {split_id} has no expected set sizes in SPLIT_COUNTS')

    # ---------- Split identity ----------
    found = compute_split_id(vae_data.test.mapping, vae_data.mapping_csv['md5'])
    if found != split_id:
        raise ValueError(f'the capped test split hashes to {found}, not {split_id}: the mapping CSV or a split setting changed')

    # ---------- Set sizes ----------
    counts = {name: len(getattr(vae_data, name)) for name in SPLIT_COUNTS[split_id]}
    if counts != SPLIT_COUNTS[split_id]:
        raise ValueError(f'set sizes {counts} are not split {split_id}\'s {SPLIT_COUNTS[split_id]}')

    # ---------- Room sets of both calls ----------
    for name, uncapped, capped in (('train', vae_data.pool, vae_data.diffusion_train), ('val', pool_val, vae_data.val),
                                   ('test', pool_test, vae_data.test)):
        if _rooms(uncapped) != _rooms(capped):
            raise ValueError(f'{name}: the uncapped and capped factory calls hold different rooms')

    # ---------- Epoch-0 draw ----------
    draw = vae_data.pool.mapping.iloc[epoch_draw(pool_room_keys(vae_data.pool), data, 0)]
    if len(draw) != len(vae_data.diffusion_train) or _identities(draw) != _identities(vae_data.diffusion_train.mapping):
        raise ValueError('the epoch-0 draw over the pool is not the diffusion split\'s training set')

    # ---------- Sample rate ----------
    if vae_data.pool.sr_target != cfg['signal']['sr']:
        raise ValueError(f'the RIRs are stored at {vae_data.pool.sr_target} Hz, the configuration expects {cfg["signal"]["sr"]}')


def data_record(vae_data: VAEData, cfg: dict) -> dict:
    """
    What vae_config.json's data section records beyond the settings: the split's filter values (the dataset defaults the
    factory's 'auto' takes), the mapping CSV's fingerprint, the draw rule and every set's size.
    """
    defaults = DATASET_DEFAULTS[cfg['data']['scene_dataset']]
    return {'filters': {k: defaults[k] for k in FILTERS}, 'mapping_csv': vae_data.mapping_csv, 'draw': DRAW_RULE,
            'counts': {name: len(getattr(vae_data, name)) for name in SPLIT_COUNTS[cfg['data']['split_id']]}}


def _rooms(ds: SoundSpacesDataset) -> set:
    return set(_room_keys(ds.mapping, ds.scene_dataset))


def _identities(mapping: pd.DataFrame) -> set:
    """The pairs a frame holds, as tuples of the split identity columns."""
    cols = [c for c in _SPLIT_ID_COLUMNS if c in mapping.columns]
    return set(mapping[cols].itertuples(index=False, name=None))


def _subset(ds: SoundSpacesDataset, positions: np.ndarray, split_name: str) -> SoundSpacesDataset:
    """A dataset over ds's rows at positions, sharing everything else with ds."""
    out = copy.copy(ds)
    out.mapping = ds.mapping.iloc[positions].reset_index(drop=True)
    out.split_name = split_name
    return out


# =============================================================================
# Per-epoch draw
# =============================================================================

def pool_room_keys(pool: SoundSpacesDataset) -> list:
    """The room of each pool row, in row order."""
    return _room_keys(pool.mapping, pool.scene_dataset)


def epoch_draw(room_keys: list, data_cfg: dict, epoch: int) -> np.ndarray:
    """
    Pool positions of epoch `epoch`'s draw, ascending: at most `max_pairs_per_room` per room, `_subsample_rooms` with seed
    data_cfg['seed'] + epoch. It runs on a frame holding only the row positions, so the draw is the split's own code.

    Args:
        room_keys: the pool's room per row (pool_room_keys)
        data_cfg:  the configuration's `data` section
        epoch:     counted from 0
    Returns:
        [n_draw] int positions
    """
    rows = pd.DataFrame({'pos': np.arange(len(room_keys))})
    return _subsample_rooms(rows, room_keys, data_cfg['max_pairs_per_room'], data_cfg['seed'] + epoch)['pos'].to_numpy()


class RedrawSampler(Sampler):
    """
    Epoch e's training RIRs: the pool positions of epoch_draw at e, in an order shuffled by a generator seeded by e.
    Epochs count from 0; call set_epoch(e) before each epoch.
    """

    def __init__(self, pool: SoundSpacesDataset, data_cfg: dict):
        self.room_keys = pool_room_keys(pool)
        self.data_cfg  = data_cfg
        self.epoch     = 0
        cap = data_cfg['max_pairs_per_room']
        self.n_draw    = sum(min(n, cap) for n in Counter(self.room_keys).values())    # the same every epoch

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def __iter__(self):
        positions = epoch_draw(self.room_keys, self.data_cfg, self.epoch)                # [n_draw]
        g = torch.Generator()
        g.manual_seed(self.epoch)
        order = torch.randperm(len(positions), generator=g).numpy()
        return iter(positions[order].tolist())

    def __len__(self):
        return self.n_draw


def gap_set(pool: SoundSpacesDataset, data_cfg: dict, epoch: int, size: int) -> SoundSpacesDataset:
    """
    The train–validation gap set of the checkpoint selected at `epoch`: `size` RIRs of that epoch's draw, chosen without
    replacement at data_cfg['seed'], in pool order.

    Args:
        pool:     the training pool, cropped or at native length
        data_cfg: the configuration's `data` section
        epoch:    the scored checkpoint's epoch, counted from 0
        size:     how many RIRs; the validation set's size
    Returns:
        a dataset over those pool rows, split name `gap_e<epoch>`
    """
    draw = epoch_draw(pool_room_keys(pool), data_cfg, epoch)                             # [n_draw]
    pick = np.random.default_rng(data_cfg['seed']).choice(len(draw), size=size, replace=False)
    return _subset(pool, np.sort(draw[pick]), f'gap_e{epoch}')


# =============================================================================
# Collate
# =============================================================================

def collate_rirs(batch: list) -> torch.Tensor:
    """The RIRs of a list of dataset samples, stacked; every other field is dropped."""
    return torch.stack([sample[0][0] for sample in batch])                              # [B, N]
