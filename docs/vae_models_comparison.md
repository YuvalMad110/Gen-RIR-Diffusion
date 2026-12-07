# VAE models — comparison

Every evaluated VAE of [plans/vae_plan.md](../plans/vae_plan.md), one row per VAE in every table. Rows are keyed as in the
plan's table: run number, β, epochs and deviation. Every VAE is at h 32, C 16, `wav+stft`, TF32 unless the deviation column
says otherwise. h is the waveform samples per latent frame and C the numbers per frame: T′ = 9,600 / h frames, compression
r = h / C. Each run's numbers come from its `outputs/vae/<id>/evaluation/summary_val.txt`.

- **Split:** the validation split of `2a27d99b498d`: all 10,071 RIRs (the full split, never a subsample), from rooms no
  training RIR comes from; 0.6 s at 16 kHz.
- **Decoding:** μ, the posterior mean, in fp32 with TF32 off. σ is not used, except in the latent table's "sample against
  μ".
- **Reconstruction error (rec):** what each run's epoch is selected on; μ decoded, KL excluded, lower is better.

$$
\text{rec} = \mathcal{L}_{\text{wave}} + 0.2\,\mathcal{L}_{\text{spec}} + 0.3\,\mathcal{L}_{\text{band}}
$$

$$
\mathcal{L}_{\text{wave}} = \alpha\,\frac{\sum_n (x - \hat{x})^2}{\sum_n x^2} + (1-\alpha)\,\frac{\sum_n (x - \hat{x})^2 / (D + \delta)}{\sum_n x^2 / (D + \delta)}, \qquad \alpha = 0.5,\ \delta = 10^{-5}
$$

  - x the reference, x̂ the decoded RIR, both at unit energy; D the reference's energy decay curve (EDC), starting at 1. The
    second half weights each sample by the inverse of the energy left, so the quiet tail counts as much as the direct sound.
  - spec: mean absolute dB difference of the STFT power at 2, 8, 32 and 64 ms windows, pooled into ⅓-octave bands, with
    the −50 dB silence floor added to both.
  - band: mean absolute dB difference of the EDCs, broadband and six octave bands, where the reference's band EDC is above
    −45 dB.
- **Reading a difference:** the **spread** row is the difference between runs 1 and 2, identical but for training
  precision, relative to run 2 unless it is in dB. A smaller difference between two VAEs is a tie. Measured at 175 epochs.

## Training

The selected epoch is the one with the lowest validation rec, counted from 0; rec is its value. Training time is the sum of
epoch times; it compares only on the same GPU. An extended run (14–16) holds its parent's epochs 0–79; where they ran on another
GPU, each cell gives the parent's epochs / the run's own.

| # | β | epochs | deviation | ID | role | GPU | training (h) | min/epoch | selected epoch | rec |
|---|---|---|---|---|---|---|---:|---:|---:|---:|
| 1 | 0 | 175 | fp32 | `vae_Dec01_01-07-42_dsief08` | first VAE, the spread sample | L40S | 17.57 | 6.01 | 174 | 0.0923 |
| 2 | 0 | 175 | — | `vae_Dec01_01-25-41_dsief08` | first VAE, the reference | L40S | 12.60 | 4.32 | 174 | 0.0892 |
| 3 | 0 | 100 | input `wav+f` | `vae_Dec01_22-16-01_dsief06` | input test B, rejected | A100 | 5.35 | 3.21 | 99 | 0.1228 |
| 4 | 0 | 100 | — | `vae_Dec01_22-17-07_dsief08` | input test A; β 0 of step 8, rejected | L40S | 7.14 | 4.28 | 99 | 0.1070 |
| 5 | 1e-3 | 100 | — | `vae_Dec02_00-34-23_dsief08` | step 8, rejected | L40S | 7.16 | 4.28 | 99 | 0.1049 |
| 6 | 1e-2 | 100 | — | `vae_Dec02_03-41-02_dsief06` | step 8, chosen β; parent of finalist 1 | A100 | 5.39 | 3.23 | 99 | 0.1080 |
| 7 | 1e-4 | 100 | — | `vae_Dec02_09-07-05_dsief08` | step 8, rejected | L40S | 7.17 | 4.30 | 99 | 0.1045 |
| 8 | 1e-1 | 100 | — | `vae_Dec02_11-30-17_dsief06` | step 8, β carried to the finals; parent of finalist 3 | A100 | 5.40 | 3.24 | 99 | 0.1077 |
| 9 | 1e-2 | 100 | h 64, C 32 | `vae_Dec02_17-31-27_dsief06` | step 10, rejected; decoding μ failed in the decay | A100 | 5.47 | 3.28 | 84 | 0.1269 |
| 10 | 1e-2 | 100 | h 16, C 8 | `vae_Dec02_17-32-28_dsief08` | step 10, rejected | L40S | 8.67 | 5.20 | 99 | 0.1039 |
| 11 | 1e-2 | 100 | h 32, C 8 | `vae_Dec02_23-03-40_dsief06` | step 10, r 4's best; parent of finalist 2 | A100 | 5.42 | 3.25 | 99 | 0.2220 |
| 12 | 1e-2 | 100 | h 16, C 4 | `vae_Dec03_02-17-41_dsief08` | step 10, rejected | L40S | 8.66 | 5.19 | 99 | 0.2239 |
| 13 | 1e-2 | 100 | h 64, C 16 | `vae_Dec03_04-32-59_dsief06` | step 10, rejected | A100 | 5.45 | 3.27 | 99 | 0.2382 |
| 14 | 1e-2 | 200 | — | `vae_Dec03_15-27-03_dsief06` | finalist 1 (r 2), run 6 extended | A100 | 10.94 | 3.31 | 199 | 0.0704 |
| 15 | 1e-2 | 200 | h 32, C 8 | `vae_Dec03_15-31-43_dsief08` | finalist 2 (r 4), run 11 extended | A100 / L40S | 4.34 / 8.75 | 3.25 / 4.37 | 199 | 0.1975 |
| 16 | 1e-1 | 200 | — | `vae_Dec04_11-26-49_dsief08` | finalist 3 (r 2), run 8 extended | A100 / L40S | 4.31 / 8.73 | 3.23 / 4.36 | 199 | 0.0868 |
| spread | | | | | | | | | | 3.4% |

## Scores

Mean over the set.

| # | β | epochs | deviation | C50 MAE (dB) | DRR MAE (dB) | T60 (%) | EDT (%) | LSD (dB) |
|---|---|---|---|---:|---:|---:|---:|---:|
| goal | | | | < 1 | < 1 | < 2 | | |
| 1 | 0 | 175 | fp32 | 0.054 | 0.121 | 0.258 | 0.314 | 1.639 |
| 2 | 0 | 175 | — | 0.044 | 0.085 | 0.255 | 0.305 | 1.501 |
| 3 | 0 | 100 | input `wav+f` | 0.094 | 0.222 | 0.397 | 0.590 | 1.826 |
| 4 | 0 | 100 | — | 0.065 | 0.158 | 0.283 | 0.385 | 1.785 |
| 5 | 1e-3 | 100 | — | 0.062 | 0.150 | 0.274 | 0.340 | 1.755 |
| 6 | 1e-2 | 100 | — | 0.064 | 0.174 | 0.291 | 0.363 | 1.810 |
| 7 | 1e-4 | 100 | — | 0.061 | 0.145 | 0.275 | 0.349 | 1.779 |
| 8 | 1e-1 | 100 | — | 0.063 | 0.182 | 0.311 | 0.405 | 1.734 |
| 9 | 1e-2 | 100 | h 64, C 32 | 0.143 | 0.182 | 0.400 | 0.718 | 1.766 |
| 10 | 1e-2 | 100 | h 16, C 8 | 0.066 | 0.151 | 0.296 | 0.367 | 1.774 |
| 11 | 1e-2 | 100 | h 32, C 8 | 0.093 | 0.238 | 0.409 | 0.574 | 2.371 |
| 12 | 1e-2 | 100 | h 16, C 4 | 0.103 | 0.287 | 0.441 | 0.656 | 2.430 |
| 13 | 1e-2 | 100 | h 64, C 16 | 0.096 | 0.296 | 0.406 | 0.605 | 2.512 |
| 14 | 1e-2 | 200 | — | 0.046 | 0.085 | 0.280 | 0.296 | 1.194 |
| 15 | 1e-2 | 200 | h 32, C 8 | 0.090 | 0.217 | 0.394 | 0.531 | 2.263 |
| 16 | 1e-1 | 200 | — | 0.054 | 0.123 | 0.274 | 0.340 | 1.484 |
| spread | | | | 24% | 42% | 1.3% | 2.7% | 9.1% |

## T60 per band

Mean over the set, %.

| # | β | epochs | deviation | 125 Hz | 250 Hz | 500 Hz | 1 kHz | 2 kHz | 4 kHz |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 175 | fp32 | 1.216 | 0.934 | 0.623 | 0.315 | 0.259 | 0.457 |
| 2 | 0 | 175 | — | 1.217 | 0.938 | 0.629 | 0.309 | 0.243 | 0.502 |
| 3 | 0 | 100 | input `wav+f` | 1.236 | 0.952 | 0.651 | 0.338 | 0.285 | 1.187 |
| 4 | 0 | 100 | — | 1.218 | 0.936 | 0.631 | 0.320 | 0.265 | 0.616 |
| 5 | 1e-3 | 100 | — | 1.218 | 0.934 | 0.632 | 0.333 | 0.284 | 0.579 |
| 6 | 1e-2 | 100 | — | 1.232 | 0.936 | 0.640 | 0.350 | 0.301 | 0.558 |
| 7 | 1e-4 | 100 | — | 1.223 | 0.938 | 0.628 | 0.325 | 0.268 | 0.606 |
| 8 | 1e-1 | 100 | — | 1.329 | 0.988 | 0.684 | 0.521 | 0.472 | 0.545 |
| 9 | 1e-2 | 100 | h 64, C 32 | 1.377 | 1.064 | 0.743 | 0.496 | 0.444 | 0.791 |
| 10 | 1e-2 | 100 | h 16, C 8 | 1.226 | 0.941 | 0.630 | 0.326 | 0.275 | 0.513 |
| 11 | 1e-2 | 100 | h 32, C 8 | 1.311 | 0.988 | 0.749 | 0.944 | 0.717 | 0.851 |
| 12 | 1e-2 | 100 | h 16, C 4 | 1.360 | 0.986 | 0.715 | 0.902 | 0.765 | 0.996 |
| 13 | 1e-2 | 100 | h 64, C 16 | 1.332 | 0.989 | 0.754 | 0.913 | 0.712 | 0.815 |
| 14 | 1e-2 | 200 | — | 1.241 | 0.942 | 0.637 | 0.333 | 0.265 | 0.393 |
| 15 | 1e-2 | 200 | h 32, C 8 | 1.291 | 0.963 | 0.679 | 0.797 | 0.707 | 0.799 |
| 16 | 1e-1 | 200 | — | 1.278 | 0.973 | 0.668 | 0.456 | 0.412 | 0.410 |
| spread | | | | 0.2% | 0.4% | 0.9% | 1.9% | 6.6% | 9.0% |

## Waveform and padding

How closely the decoded waveform follows the reference, sample by sample, in each part of the RIR the design sets a goal
for, and whether the padding after the RIR's real end decodes as silence. Median over the set unless the column says
otherwise. Spread in dB, peak in percentage points.

| # | β | epochs | deviation | direct SNR (dB) | sparse SNR (dB) | decay SNR (dB) | peak at 0 (%) | band late, worst (dB) | band drift, worst (dB) | padding, median (dB) | padding, p95 (dB) | padding, max (dB) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| goal | | | | ≥ 10 | ≥ 6 | | | ±0.3 | ±0.5 | ≤ 0 | | |
| 1 | 0 | 175 | fp32 | 39.14 | 14.83 | 8.37 | 96.4 | −0.001 | +0.014 | −36.77 | −21.91 | 10.79 |
| 2 | 0 | 175 | — | 38.40 | 17.72 | 8.07 | 97.8 | −0.003 | +0.013 | −37.12 | −21.70 | 14.59 |
| 3 | 0 | 100 | input `wav+f` | 35.40 | 12.73 | 7.70 | 94.8 | −0.006 | +0.028 | −35.17 | −21.45 | 9.43 |
| 4 | 0 | 100 | — | 36.93 | 14.00 | 7.80 | 95.6 | −0.003 | +0.013 | −36.47 | −20.09 | 11.87 |
| 5 | 1e-3 | 100 | — | 36.67 | 14.23 | 7.93 | 95.5 | −0.003 | +0.011 | −28.52 | −19.76 | 12.70 |
| 6 | 1e-2 | 100 | — | 36.50 | 13.47 | 7.93 | 95.1 | −0.012 | +0.013 | −36.77 | −21.88 | 12.32 |
| 7 | 1e-4 | 100 | — | 37.88 | 14.20 | 7.85 | 95.8 | −0.002 | +0.013 | −35.71 | −20.06 | 8.12 |
| 8 | 1e-1 | 100 | — | 36.37 | 13.56 | 9.22 | 95.1 | −0.024 | +0.015 | −35.18 | −21.80 | 9.59 |
| 9 | 1e-2 | 100 | h 64, C 32 | 34.30 | 13.37 | 8.18 | 94.7 | −0.071 | −0.064 | −25.99 | −19.10 | 13.13 |
| 10 | 1e-2 | 100 | h 16, C 8 | 37.08 | 14.09 | 7.79 | 95.7 | −0.007 | +0.017 | −36.42 | −22.41 | 8.38 |
| 11 | 1e-2 | 100 | h 32, C 8 | 34.20 | 11.54 | 4.85 | 94.4 | −0.017 | +0.037 | −34.64 | −20.10 | 10.82 |
| 12 | 1e-2 | 100 | h 16, C 4 | 33.50 | 10.69 | 5.17 | 93.7 | −0.019 | +0.032 | −32.34 | −19.24 | 8.26 |
| 13 | 1e-2 | 100 | h 64, C 16 | 32.06 | 10.45 | 4.56 | 93.9 | −0.016 | +0.021 | −34.73 | −19.26 | 13.47 |
| 14 | 1e-2 | 200 | — | 39.69 | 18.81 | 10.44 | 97.6 | −0.003 | +0.007 | −37.49 | −23.04 | 9.90 |
| 15 | 1e-2 | 200 | h 32, C 8 | 35.21 | 11.96 | 5.52 | 94.6 | −0.014 | +0.031 | −34.86 | −20.77 | 15.01 |
| 16 | 1e-1 | 200 | — | 38.69 | 15.93 | 9.86 | 96.4 | +0.017 | +0.015 | −33.09 | −22.74 | 8.83 |
| spread | | | | 0.74 | 2.89 | 0.30 | 1.4 | 0.002 | 0.001 | 0.35 | 0.21 | 3.80 |

- **SNR:** 10·log10 Σx² / Σ(x − x̂)² over a part of the RIR: its energy over the error's.
  - direct: ±1.25 ms around the reference's peak;
  - sparse: 1.25 to 30 ms after the peak, the early reflections;
  - decay: from 30 ms after the peak to where the reference's EDC has fallen 40 dB.
- **peak at 0:** share of RIRs whose decoded peak lies on the reference's peak sample.
- **band late:** per octave band, the decoded energy left after the reference band's −40 dB point, over the reference's, in
  dB; + is too loud.
- **band drift:** band late minus the same quantity at the −15 dB point: the tail's slope error; 0.5 dB ≈ 2% T60.
- **worst:** the band whose median is largest in magnitude, of broadband and the six octave bands.
- **padding level:** per RIR, the decoded power over the padding samples P, relative to the silence floor: −50 dB of the
  RIR's energy spread over its N = 9,600 samples (x̂ at unit energy).

$$
\text{padding level} = 10\log_{10}\frac{\frac{1}{|P|}\sum_{n \in P}\hat{x}_n^2}{10^{-5}/N}
$$

  0 dB is as loud as the floor; below 0 is quieter, the goal; −30 dB is 1,000 times less power than the floor. Over the
  10,071 RIRs:
  - **padding, median:** half the RIRs have a padding level below this value;
  - **padding, p95:** 95% of the RIRs have a padding level below this value;
  - **padding, max:** the padding level of the RIR with the loudest padding.

## Latent

What β regularises. For each latent number the encoder outputs a mean μ and a variance σ²; training decodes a sample
μ + σ·ε, and the KL term, weighted by β, pulls each posterior towards N(0, 1). β 0 has no KL term, so its runs have no row.

| # | β | epochs | deviation | KL per RIR (nats) | KL per latent number (nats) | active channels | sample against μ: rec change | sample better (% of RIRs) |
|---|---|---|---|---:|---:|---:|---:|---:|
| 5 | 1e-3 | 100 | — | 21397.8 | 4.46 | 16 of 16 | +0.07% | 32.4 |
| 6 | 1e-2 | 100 | — | 13133.3 | 2.74 | 16 of 16 | +1.50% | 0.2 |
| 7 | 1e-4 | 100 | — | 51220.8 | 10.67 | 16 of 16 | +0.03% | 23.0 |
| 8 | 1e-1 | 100 | — | 6127.4 | 1.28 | 15 of 16 | +13.31% | 0.0 |
| 9 | 1e-2 | 100 | h 64, C 32 | 13273.9 | 2.77 | 32 of 32 | — | — |
| 10 | 1e-2 | 100 | h 16, C 8 | 13174.0 | 2.74 | 8 of 8 | — | — |
| 11 | 1e-2 | 100 | h 32, C 8 | 7214.6 | 3.01 | 8 of 8 | — | — |
| 12 | 1e-2 | 100 | h 16, C 4 | 7754.2 | 3.23 | 4 of 4 | — | — |
| 13 | 1e-2 | 100 | h 64, C 16 | 7208.8 | 3.00 | 16 of 16 | — | — |
| 14 | 1e-2 | 200 | — | 12656.5 | 2.64 | 16 of 16 | +2.40% | 0.1 |
| 15 | 1e-2 | 200 | h 32, C 8 | 7348.9 | 3.06 | 8 of 8 | +0.40% | 5.2 |
| 16 | 1e-1 | 200 | — | 6323.4 | 1.32 | 15 of 16 | +17.22% | 0.0 |

- **KL per RIR:** KL(q(z|x) ‖ N(0, 1)) summed over the C × T′ latent numbers (16 × 300 at h 32, C 16); median over the set.
- **KL per latent number:** KL per RIR ÷ C·T′; how much each number carries, comparable across latent sizes.
- **active channels:** channels whose μ varies across RIRs (variance above 0.01); a channel below it carries nothing.
- **sample against μ:** the change in rec when decoding μ + σ·ε instead of μ, mean over the set, and the share of RIRs the
  sample decodes better. Near 0: the posterior's noise costs nothing. From
  `/home/yuvalmad/temp/vae_step7/probe_full/<id>.log`; — where not probed.

## Noise sets

Decoding μ + k·std·ε, with std each channel's spread of μ over the 49,807 training RIRs of the diffusion split (not σ) and
one ε at seed 42: how the decoder tolerates an imprecise latent, as diffusion will produce. Reported, never selected on:
nothing shows it predicts diffusion quality, and runs 1 and 2 differ by up to 4.5× here. Each cell: k 0.1 / k 0.2.

| # | β | epochs | deviation | C50 MAE (dB) | T60 (%) | band late, worst (dB) | padding, median (dB) |
|---|---|---|---|---:|---:|---:|---:|
| 1 | 0 | 175 | fp32 | 2.039 / 4.369 | 452.208 / 430.289 | +15.343 / +20.016 | +26.13 / +29.02 |
| 2 | 0 | 175 | — | 1.331 / 3.130 | 104.752 / 95.883 | +14.416 / +16.557 | +1.97 / +4.11 |
| 3 | 0 | 100 | input `wav+f` | 3.199 / 6.467 | 403.572 / 421.621 | +16.567 / +20.790 | +26.10 / +31.44 |
| 4 | 0 | 100 | — | 1.413 / 3.105 | 86.058 / 46.943 | +13.872 / +12.060 | −5.15 / −4.95 |
| 5 | 1e-3 | 100 | — | 0.416 / 1.373 | 75.951 / 115.955 | +8.849 / +14.330 | +1.81 / +4.33 |
| 6 | 1e-2 | 100 | — | 0.120 / 0.267 | 2.177 / 8.213 | +0.665 / +2.225 | −17.81 / −11.99 |
| 7 | 1e-4 | 100 | — | 1.467 / 3.455 | 422.976 / 407.303 | +14.099 / +19.274 | +23.87 / +27.03 |
| 8 | 1e-1 | 100 | — | 0.250 / 0.486 | 1.753 / 3.437 | +0.124 / +0.471 | −32.23 / −28.72 |
| 9 | 1e-2 | 100 | h 64, C 32 | 0.121 / 0.296 | 3.715 / 14.852 | +1.317 / +3.787 | −14.95 / −10.52 |
| 10 | 1e-2 | 100 | h 16, C 8 | 0.108 / 0.262 | 7.132 / 36.879 | +2.773 / +6.559 | −9.63 / −4.06 |
| 11 | 1e-2 | 100 | h 32, C 8 | 0.159 / 0.327 | 1.637 / 4.428 | +0.410 / +1.355 | −22.54 / −17.15 |
| 12 | 1e-2 | 100 | h 16, C 4 | 0.205 / 0.452 | 2.974 / 11.174 | +1.300 / +3.835 | −12.66 / −7.73 |
| 13 | 1e-2 | 100 | h 64, C 16 | 0.191 / 0.393 | 2.203 / 6.006 | +0.396 / +1.444 | −21.78 / −16.55 |
| 14 | 1e-2 | 200 | — | 0.115 / 0.266 | 1.377 / 3.875 | +0.280 / +1.035 | −23.65 / −17.98 |
| 15 | 1e-2 | 200 | h 32, C 8 | 0.176 / 0.367 | 1.762 / 4.697 | +0.473 / +1.470 | −22.41 / −17.29 |
| 16 | 1e-1 | 200 | — | 0.247 / 0.487 | 1.671 / 3.270 | +0.113 / +0.430 | −31.54 / −29.16 |
| spread | | | | 1.5× / 1.4× | 4.3× / 4.5× | 0.93 / 3.46 | 24.16 / 24.91 |

Spread as run 1 over run 2 for C50 and T60, in dB for the other two. Columns as in Scores and Waveform and padding.

## Train–validation gap

The same scoring on 10,071 training RIRs of the selected epoch's own draw, as the ratio of their mean to validation's.
About 1: the VAE reconstructs rooms it never saw as well as its training rooms, so no overfitting. Rooms with more than 100
RIRs draw different RIRs every epoch, so this is not a fixed training set.

| # | β | epochs | deviation | C50 MAE | DRR MAE | T60 | EDT |
|---|---|---|---|---:|---:|---:|---:|
| 1 | 0 | 175 | fp32 | 0.93 | 0.93 | 0.87 | 0.95 |
| 2 | 0 | 175 | — | 0.95 | 0.86 | 0.86 | 0.98 |
| 3 | 0 | 100 | input `wav+f` | 0.96 | 0.98 | 0.88 | 0.97 |
| 4 | 0 | 100 | — | 0.94 | 0.89 | 0.86 | 1.00 |
| 5 | 1e-3 | 100 | — | 0.93 | 0.98 | 0.86 | 1.00 |
| 6 | 1e-2 | 100 | — | 0.95 | 0.89 | 0.84 | 0.97 |
| 7 | 1e-4 | 100 | — | 0.92 | 0.91 | 0.86 | 0.99 |
| 8 | 1e-1 | 100 | — | 1.01 | 0.90 | 0.85 | 1.01 |
| 9 | 1e-2 | 100 | h 64, C 32 | 0.95 | 0.86 | 0.92 | 1.03 |
| 10 | 1e-2 | 100 | h 16, C 8 | 0.95 | 0.91 | 0.86 | 1.01 |
| 11 | 1e-2 | 100 | h 32, C 8 | 1.00 | 0.98 | 0.88 | 1.01 |
| 12 | 1e-2 | 100 | h 16, C 4 | 1.00 | 0.96 | 0.88 | 1.00 |
| 13 | 1e-2 | 100 | h 64, C 16 | 1.00 | 0.99 | 0.87 | 1.00 |
| 14 | 1e-2 | 200 | — | 0.94 | 0.94 | 0.84 | 0.95 |
| 15 | 1e-2 | 200 | h 32, C 8 | 0.95 | 0.91 | 0.88 | 0.97 |
| 16 | 1e-1 | 200 | — | 0.98 | 1.09 | 0.83 | 0.98 |

## Reviews

### Step 7 — encoder input

- `wav+stft` (run 4) over `wav+f` (run 3). Beyond the spread for `wav+f`: rec +15%, T60 +40%, EDT +53%, 4 kHz T60 1.9×;
  C50 narrowly. Tied: DRR, the waveform SNRs, band levels, padding, LSD.

### Step 8 — β

- **β 1e-2** (run 6) for the shape rounds. Decoding μ, it ties β 0 but for T60 +3%. Under 0.1-std latent noise both the
  tail and the early part hold: T60 2.2%, late level +0.67 dB, C50 0.12 dB, direct SNR −1.2 dB. All 16 channels active.
- **Rejected β 0, 1e-4, 1e-3:** 0.1-std latent noise makes the tail 9–14 dB too loud, T60 76–423%. β 1e-4 is deterministic
  in practice: σ² ~1e-5, a sample decodes as μ.
- **β 1e-1** (run 8) carried to the finals, at the final shape. Decoding μ, beyond the spread against β 0: T60 +10%, EDT
  +5%, T60 at 1–2 kHz +60–80%; one channel at the prior. Under noise its tail holds best (T60 1.8%, late level +0.12 dB)
  and its early part worst (direct SNR −5.7 dB).

### Step 10 — shape

- **r decides, h barely does.** At r 4 rec is 2.05–2.20× run 6's, behind beyond the spread on C50, T60, EDT, T60 at
  1–2 kHz, direct and decay SNR; every guideline is still met by ≥ 2×. No curve closes on run 6 by epoch 99 (run 9 aside),
  so 100 epochs do not misrank a shape.
- **Finalists, all at h 32**, extended to 200 epochs:
  1. C 16 (r 2), β 1e-2 (run 6): the best reconstruction.
  2. C 8 (r 4), β 1e-2 (run 11): the compressed candidate, since compression's value is a generation question. Best at r 4:
     h 16 ties it on rec but is +8% on T60 and +14% on EDT; h 64 is +7% on rec and −2.1 dB on direct SNR. Under latent
     noise its tail holds best of the round (k 0.1: T60 1.6%, late level +0.41 dB).
  3. C 16, β 1e-1 (run 8), as decided at step 8.
- **Rejected h 16** (runs 10, 12): ties h 32 at r 2, behind at r 4; the weakest tail under latent noise (r 2, k 0.1: T60
  7.1%, late level +2.8 dB); twice the latent frames.
- **Rejected h 64** (runs 9, 13): at r 4 behind h 32. Run 9 does not measure its shape. From epoch 81 its decoder failed on
  μ while decoding a sample stayed good (epoch 99: rec 0.354 against 0.110), and its selected epoch 84 was already affected.
  Decoding a sample it ties run 6, so a healthy run could at best tie h 32, C 16; its one gain, 150 latent frames, diffusion
  does not need.
- **β 1e-2 holds for every shape:** KL 3.0–3.2 nats per latent number at r 4 (β 1e-3: 4.46), no tail failure under noise.
- Shape round 2 and the input check (`wav`, `wav+comp`) dropped; `wav+stft` is final.
