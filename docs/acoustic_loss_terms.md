# Acoustic Loss Terms

Two optional terms added to the noise loss: clarity (`c50_loss`) and decay curve (`edc_loss`). Equations in
[diffusion_loss_equations.md](diffusion_loss_equations.md); code in `trainer.py` (`_c50_term`, `_edc_term`,
`_timestep_weight`) and `utils/signal_proc.py` (`batch_c50`, `batch_edc_error`). Run results in
[mp3d_model_experiments_log.md](mp3d_model_experiments_log.md).

Both terms read the **one-shot denoised estimate** x̂₀, reconstructed from the noise prediction in one algebraic
step — not the sampler's iterative output. Both measure on the un-scaled waveform, so they read the signal the
evaluation reads. Both weight each sample by its own diffusion timestep.

## The two terms

| | clarity | decay curve |
|---|---|---|
| quantity | C50 of x̂₀ against the reference's | Schroeder decay curve of each, point by point |
| error | mean absolute, dB | mean squared, dB² (`form: db`) or linear |
| absolute level | carried into the error | removed — both curves are normalised to start at 1 |
| window | energy ratio across the 50 ms after the peak | from the peak to `floor_db` below the start |

## Parameters and how each was picked

### `weight` — from a gradient-norm ratio, never from the loss values

The terms are in unrelated units to the noise loss, so a weight has no meaning on its own. The probes measure
`noise |grad| / term |grad|` over many batches and report the median; a weight of `s × ratio` makes the term
contribute `s` times the gradient the noise loss puts on the parameters. `s` is the only interpretable dial:
at 1.0 the term pulls as hard as the objective that makes generation coherent, at 0.1 it is a nudge.

| run | term | ratio | `s` | weight |
|---|---|---|---|---|
| Nov12_22-30-50 | c50 | 1.1859e-03 | 0.05 | 5.93e-05 |
| Nov12_22-33-30 | c50 | 1.1859e-03 | 0.20 | 2.37e-04 |
| Nov16_01-16-23, Nov18_21-44-57 | edc db | 7.8862e-04 | 0.20 | 1.58e-04 |
| Nov16_01-26-46 | edc linear | 1.6393e+01 | 0.20 | 3.28 |
| waveform + edc, p 0.7 (Nov 22) | edc db | 4.1085e-04 | 0.30 | 1.2326e-04 |
| spectrogram + edc, p 0.7 (Nov 22) | edc db | 7.1765e-04 | 0.30 | 2.1530e-04 |

The ratio is measured **under** the weighting, so changing `min_snr_gamma` or `snr_power` invalidates it.

### `min_snr_gamma` — a σ correction, not a tuning knob

The weight uses the coded ratio ᾱ/(1−ᾱ), which is the SNR of a unit-variance x₀. The true SNR is
ᾱσ²/(1−ᾱ). Since the term normalises by the weight sum, the constant 1/σ² cancels and only the **clamp
position** carries, so reproducing a clamp at true SNR γ₀ needs `min_snr_gamma` = γ₀/σ².

Measured σ of the model input: **0.5109** spectrogram, **1.0308** waveform (the waveform's `rir_gain` was
designed for σ = 1). So γ 20 on the spectrogram and γ 5 on the waveform clamp at the same place, true SNR ≈ 5.
The four runs before Nov18 used γ 5 on the spectrogram, clamping at true SNR 1.3.

### `snr_power` — flattens the weight's decline with t

`w(t) = min(SNR(t), min_snr_gamma) ^ snr_power`. At 1.0 the weight is the plain clamped SNR, which is what the
noise loss carries by construction. That profile is wrong for an acoustic term: the SNR falls faster with t than
the acoustic error grows, so the term spends itself on the low timesteps. Share of the decay term's mass,
integrated over a uniform t:

| | t ≤ 200 | 200–400 | 400–700 | t > 700 |
|---|---|---|---|---|
| spectrogram, γ 20, p = 1 | 0.58 | 0.34 | 0.08 | 0.001 |
| spectrogram, γ 20, p = 0.7 | 0.37 | 0.42 | 0.21 | 0.008 |
| waveform, γ 5, p = 1 | 0.34 | 0.50 | 0.16 | 0.002 |
| waveform, γ 5, p = 0.7 | 0.19 | 0.49 | 0.31 | 0.012 |

0.7 was chosen over √SNR (p = 0.5), which over-corrects — it moves the peak contribution to t = 400–500 and
puts half the mass above t = 400. The published levers all sit in the same family and none is designed for a
term whose error grows six orders of magnitude across the schedule: Min-SNR-γ (Hang et al., ICCV 2023) is what
`min_snr_gamma` implements, Soft-Min-SNR (Crowson et al., 2024) only rounds the clamp's kink and leaves the
high-t tail identical, P2 (Choi et al., CVPR 2022) compresses the range from the top and reaches roughly p = 0.85.

### Decay term only

| | value | basis |
|---|---|---|
| `form` | `db` | `linear` puts nearly all weight in the first 50 ms; the error we carry is in the tail |
| `floor_db` | 30 | clamps both curves 30 dB below their start, which bounds the log's gradient (the reference is zero-padded and its energy reaches zero) and ends each sample's comparison at `floor_db`·T60/60 seconds — half the rt60, 188 ms at the median |
| `min_post_peak_ms` | 250 | a shorter shared post-peak window sits the sample out of the term |
| `energy_floor` | 1e-20 | the window energy below which a sample carries no curve, and the lower bound on the normaliser |

### Clarity term only

`eps` 1e-10, added to both energies before the log, bounding the gradient where either approaches zero.

## Probes

All three load a trained run, repeat the trainer's forward pass in **full precision** (deliberate: no loss
scaler sits in the gradient norms) and write their report into the run directory. Full precision plus a
retained graph costs about double training's activation memory, so a large model needs `--batch-size`.

| probe | measures | writes |
|---|---|---|
| `debug/c50_weight_probe.py` | the clarity term's gradient-norm ratio | `c50_weight_probe.txt` |
| `debug/edc_weight_probe.py` | the decay term's gradient-norm ratio, per `form` | `edc_weight_probe_<form>[_p<power>].txt` |
| `debug/timestep_trust_probe.py` | both terms' error against a fixed timestep ladder, with no gradients | `timestep_trust_probe.txt` |

```
python3 debug/edc_weight_probe.py --run <run_dir> --form db --min-snr-gamma 20 --snr-power 0.7
python3 debug/timestep_trust_probe.py --run <run_dir>
```

`timestep_trust_probe.py` holds a few batches and noises each to every rung of
`(0, 10, 20, 40, 60, 80, 100, 130, 160, 200, 250, 300, 400, 500, 600, 700, 800, 900, 999)` rather than to a
random timestep, then reports, per rung: the correlation between the estimate's clarity and the reference's,
the clarity MAE and bias, the spread of both, the decay-curve error, and its decomposition into a mean signed
offset and the share of the error that offset accounts for. It also reports the measured σ, which is where the
`min_snr_gamma` numbers above come from.

`c50_weight_probe.py` has no `--snr-power` flag and always probes at 1.0.

## Results

Headline metrics on split `2a27d99b498d`, against the golden `Oct24_22-00-05_dsief08`. Every score here was
sampled with the ±1 clip on; see "Sampling clip" in the experiment log.

| run | term | T60 % fit | LSD (dB) | C50 MAE (dB) | DRR (dB) |
|---|---|---|---|---|---|
| Oct24_22-00-05 | — (golden) | 8.34 | 6.89 | 8.46 | 5.11 |
| Nov12_22-30-50 | c50 5.93e-05 | 12.22 | 7.31 | 9.66 | 5.81 |
| Nov12_22-33-30 | c50 2.37e-04 | 9.84 | 6.97 | 9.57 | 5.37 |
| Nov16_01-16-23 | edc db, γ 5, 70 ep | 12.78 | 6.99 | 9.05 | 5.53 |
| Nov16_01-26-46 | edc linear, γ 5, 70 ep | 16.87 | 6.96 | 9.63 | 6.58 |
| Nov18_21-44-57 | edc db, γ 20 | 10.46 | 6.87 | 8.54 | 5.12 |

Decomposed:

| | C50 bias | C50 std | DRR bias | DRR std | EDT MAE | EDC dist |
|---|---|---|---|---|---|---|
| golden | −8.27 | 3.94 | −3.65 | 4.92 | 0.181 | 92.90 |
| c50 5.93e-05 | −9.56 | 3.95 | −4.73 | 5.14 | 0.237 | 80.31 |
| c50 2.37e-04 | −9.47 | 3.84 | −4.22 | 4.92 | 0.213 | 84.64 |
| edc db, γ 5 | −8.91 | 3.90 | −4.37 | 5.10 | 0.209 | 68.19 |
| edc db, γ 20 | −8.36 | 3.97 | −3.58 | 5.03 | 0.197 | 71.17 |
| edc linear | −9.55 | 3.81 | −5.91 | 5.03 | 0.221 | 69.32 |

C50 spread is 3.81–3.97 across every run including the golden. EDC distance falls 23–27% under the decay term.
Crossings T60 falls ~11% under every term. The two γ 5 EDC runs trained 70 epochs against the others' 100.

Two runs trained from 2026-11-22, both at `snr_power` 0.7 and `s` = 0.30, 100 epochs, differing only in domain:
`model_config_VisualCond_MP3D_waveform_edc_db.json` (γ 5, weight 1.2326e-04) against Nov17_19-08-10, and
`model_config_VisualCond_MP3D_edc_db_p07.json` (γ 20, weight 2.1530e-04) against the golden.

## Notes not visible in the code

- **The clarity term's error is almost entirely bias, the decay term's is not.** From t = 40 up, ≥95% of the
  clarity error is a single signed offset; the decay term's bias share stays between 0.001 and 0.162 across the
  whole ladder. The cause is structural: `batch_edc_error` normalises both curves to start at 1, which removes
  the level offset `batch_c50` absorbs into its ratio.

- **The denoised estimate never collapses to a constant.** Clarity correlation stays ≥ 0.67 at t = 999 on both
  domains, and the spread of the generated clarity *rises* at high t rather than falling. The conditioning
  carries what the noisy input loses, so the estimate falls back on a sample-specific conditional, not the
  dataset mean. The per-sample weight is therefore suppressing timesteps that still carry usable signal, which
  is what `snr_power` addresses.

- **Subtracting a batch-mean clarity offset was considered and rejected.** The batch is arbitrary, so its shared
  offset has no meaning; worse, in training every sample in a batch carries its own timestep, so one batch mean
  would average offsets differing by orders of magnitude.

- **`floor_db` was considered at 10 and rejected.** It would aim the term at the C50 window, but C50 is a ratio
  of early to late energy, so truncating at 10 dB removes its denominator.

- **At `scale_exponent` 1 the un-scaling imposes the full exp(−kτ) envelope from the conditioning rt60.** The
  decay is handed to the output rather than generated, so the fitted T60 of every scaled run reads the
  conditioning as much as it reads the model. This bounds how much any decay-shaped loss term can be expected
  to move T60.

- **Eval loss does not rank runs by acoustic quality** — the waveform run at `scale_exponent` 0.5
  (`Nov19_00-55-17`) beats the one at 1.0 (`Nov17_19-08-10`) on loss, 0.0557 against 0.0986, and is worse on
  every acoustic metric. It remains the objective that makes generation work, which is why the gradient ratio
  calibrates influence against it rather than quality.
