# Diffusion Loss — Equations

Every quantity the training loss is built from, in the order the forward step computes them.
Implementation lives in `trainer.py` (`_noise_loss`, `_denoised_waveforms`, `_timestep_weight`,
`_c50_term`, `_edc_term`) and `utils/signal_proc.py` (`batch_c50`, `batch_edc_error`).

## Symbols

| | |
|---|---|
| $x_0$ | the model input: the RIR as a 1×T image or a 2×F×N STFT, multiplied by `rir_gain` |
| $g$ | `rir_gain` |
| $a$ | `scale_exponent`, the share of the decay `scale_rir` flattens |
| $k$ | decay rate, $k = 3\ln 10 / T_{60}$ |
| $\tau$ | time within the waveform, in seconds |
| $t$ | diffusion timestep, $0 \le t < 1000$ |
| $\bar\alpha_t$ | the scheduler's cumulative signal coefficient |
| $\sigma$ | standard deviation of $x_0$ across the training split |
| $c$ | the conditioning: 11 scalars through the Fourier encoder and MLP, plus 5 image token sets |
| $\gamma$ | `min_snr_gamma` |
| $\rho$ | `snr_power` |
| $\lambda$ | a term's `weight` |

## Signal preparation

The dataset RIR is flattened by the collate, then scaled by the gain:

$$\text{flattened}(\tau) = \text{rir}(\tau)\cdot e^{\,a k \tau}, \qquad x_0 = g \cdot \mathcal{T}\big(\text{flattened}\big)$$

where $\mathcal{T}$ is the identity reshape on the waveform domain and the STFT on the spectrogram domain.

## Forward process

$$x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\;\varepsilon, \qquad \varepsilon \sim \mathcal{N}(0, I)$$

## Noise loss

The objective the model is actually trained on, a mean over the batch and every element:

$$\mathcal{L}_\varepsilon = \Big\| \hat\varepsilon\big(x_t, t, c\big) - \varepsilon \Big\|^2$$

With `loss_weighting: rt60_binary` the squared error is masked to zero past $T_{60}\cdot|\text{db\_threshold}|/60$ seconds before the mean.

## Denoised estimate

The acoustic terms are not read off $\hat\varepsilon$ but off the clean signal it implies, in one algebraic step:

$$\hat x_0 = \frac{x_t - \sqrt{1-\bar\alpha_t}\;\hat\varepsilon}{\sqrt{\bar\alpha_t}}$$

Substituting the forward process gives the error exactly:

$$\hat x_0 - x_0 = \sqrt{\frac{1-\bar\alpha_t}{\bar\alpha_t}}\;\big(\varepsilon - \hat\varepsilon\big)$$

so the noise-prediction error reaches the estimate amplified by the inverse square root of the
signal-to-noise ratio. This is a single shot from $x_t$, not the sampler's iterative walk.

Both sides are returned to a waveform at natural decay before any metric is taken:

$$\tilde x(\tau) = \mathcal{T}^{-1}\big(\hat x_0\big)(\tau) \cdot \frac{e^{-a k \tau}}{g}$$

and the reference gets the same treatment, so the two are measured alike.

## Per-sample weight

$$\mathrm{SNR}(t) = \frac{\bar\alpha_t\,\sigma^2}{1-\bar\alpha_t}, \qquad
\mathrm{SNR}_{\text{code}}(t) = \frac{\bar\alpha_t}{1-\bar\alpha_t}, \qquad
w(t) = \min\!\big(\mathrm{SNR}_{\text{code}}(t),\, \gamma\big)^{\rho}$$

$\rho = 1$ keeps the full clamped SNR; below 1 it flattens the weight's fall-off, so the high timesteps keep more of it.
The coded form assumes $\sigma = 1$ and so reads high by $1/\sigma^2$. Both terms divide by $\sum_i w(t_i)$,
which cancels any constant factor, so only the clamp position carries: reproducing a clamp at
$\mathrm{SNR} = \gamma_0$ needs $\gamma = \gamma_0/\sigma^2$.

## Clarity term

With $p$ the index of each signal's own peak and $N_{50}$ the samples in 50 ms:

$$C_{50}(\tilde x) = 10\log_{10} \frac{\sum_{n=p}^{\,p+N_{50}} \tilde x^2[n] + \epsilon}
{\sum_{n>p+N_{50}} \tilde x^2[n] + \epsilon}$$

$$\mathcal{L}_{C_{50}} = \frac{\sum_i w(t_i)\,\big|\,C_{50}(\tilde x_i) - C_{50}(x_i)\,\big|}{\sum_i w(t_i)}$$

## Decay-curve term

Each curve is Schroeder backward integration anchored at that signal's own peak and normalised by the
energy of the window the pair shares, so both start at 1 and no absolute level survives:

$$E_i[n] = \frac{\sum_{m=n}^{L_i-1} \tilde x_i^2[\,m + p_i\,]}
{\max\!\Big(\sum_{m=0}^{L_i-1} \tilde x_i^2[\,m + p_i\,],\; \eta\Big)}$$

The `db` form compares them in decibels, clamped `floor_db` below their start at $f = 10^{-\text{floor\_db}/10}$;
the `linear` form compares $E$ directly:

$$d_i[n] = 10\log_{10}\max\big(E_i^{\text{pred}}[n],\, f\big) - 10\log_{10}\max\big(E_i^{\text{ref}}[n],\, f\big)$$

$$e_i = \frac{1}{L_i}\sum_{n=0}^{L_i-1} d_i[n]^2, \qquad
\mathcal{L}_{\text{EDC}} = \frac{\sum_i w(t_i)\, e_i}{\sum_i w(t_i)}$$

A sample sits out of either term when its window is shorter than `min_post_peak_ms` or its window energy
reaches `energy_floor`.

## Total

$$\mathcal{L} = \mathcal{L}_\varepsilon \;+\; \lambda_{C_{50}}\,\mathcal{L}_{C_{50}} \;+\; \lambda_{\text{EDC}}\,\mathcal{L}_{\text{EDC}}$$

Each $\lambda$ is set from the ratio of gradient norms, not from the ratio of loss values, since the three
terms are in unrelated units. `debug/c50_weight_probe.py` and `debug/edc_weight_probe.py` measure it: a
weight of $s \cdot \text{ratio}$ makes the term carry $s$ times the noise loss's gradient.
