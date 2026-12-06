import torch
from typing import List, Tuple
from utils.signal_proc import zero_tail


def scale_collate_fn(sr: float,
                     db_cutoff: float = -40.0,
                     apply_zero_tail: bool = False,
                     use_rt60: bool = False):
    """
    Factory that returns a collate function for use with DataLoader.

    The SoundSpaces dataset guarantees that __getitem__ returns a mono RIR tensor
    of shape [1, T]. The collate assumes this contract. The RIRs stay at their natural
    decay; the run's DomainConverter scales them in the training step.

    The returned function produces a dict batch with keys:
        'rir'         — [B, T] natural waveform
        'room_dim'    — [B, 3]
        'mic_loc'     — [B, 3]
        'speaker_loc' — [B, 3]
        'scene'       — list[str]         scene name per sample
        'sample_id'   — list[str]         '<scene>/<receiver_idx>_<source_idx>' per sample
        'rt60'        — [B]              when use_rt60=True
        'images'      — [B, N, 3, H, W]  when images are present
                        N = number of images per RIR sample. Currently N=1 (one receiver→source RGB per pair);
                        the design supports N>1 for future additions (e.g. overview images).

    Args:
        sr:              sample rate of the RIRs
        db_cutoff:       dB level the zero-tail cutoff point is read at
        apply_zero_tail: whether to zero the signal after the db_cutoff point
        use_rt60:        must match the dataset's own use_rt60, since it sets how many fields each sample carries
    """

    def _process_rirs(rirs):
        # Stack mono RIRs [1, T] → [B, 1, T], then squeeze to [B, T] for processing
        batch_rirs = torch.stack(rirs).squeeze(1)  # [B, T]

        if apply_zero_tail:
            batch_rirs = zero_tail(batch_rirs, sr, db_cutoff)

        return batch_rirs

    def _stack_locs(room_dims, mic_locs, speaker_locs):
        return {
            'room_dim':    torch.stack([torch.tensor(r, dtype=torch.float32) for r in room_dims]),
            'mic_loc':     torch.stack([torch.tensor(m, dtype=torch.float32) for m in mic_locs]),
            'speaker_loc': torch.stack([torch.tensor(s, dtype=torch.float32) for s in speaker_locs]),
        }

    def soundspaces_collate(batch: List[Tuple]) -> dict:
        # Tuple layout: (rir, room_dim, mic_loc, speaker_loc, images, scene, sample_id[, rt60])
        n_fields = 8 if use_rt60 else 7
        if len(batch[0]) != n_fields:
            raise ValueError(f"soundspaces_collate: use_rt60={use_rt60} expects {n_fields} fields per sample, "
                f"got {len(batch[0])} — the collate and the dataset disagree on use_rt60.")

        if use_rt60:
            rirs, room_dims, mic_locs, speaker_locs, images, scenes, sample_ids, rt60s = zip(*batch)
            rt60 = torch.tensor(rt60s, dtype=torch.float32)
        else:
            rirs, room_dims, mic_locs, speaker_locs, images, scenes, sample_ids = zip(*batch)
            rt60 = None

        d = {
            'rir':       _process_rirs(rirs),
            'scene':     list(scenes),
            'sample_id': list(sample_ids),
            **_stack_locs(room_dims, mic_locs, speaker_locs),
        }
        if rt60 is not None:
            d['rt60'] = rt60
        # Images may be None when image_root is not set or a file is missing
        if images[0] is not None:
            d['images'] = torch.stack(images)   # [B, N, 3, H, W]
        return d

    return soundspaces_collate
