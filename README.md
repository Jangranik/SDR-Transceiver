# QPSK Software-Defined Radio Modem with Timing and Carrier Recovery

A complete QPSK digital radio modem written from scratch in Python/NumPy: pulse shaping, matched filtering, and closed-loop timing (Gardner) and carrier (Costas) recovery. In simulation, the receiver performs at the theoretical bit-error-rate limit despite unknown timing offsets, clock drift, and phase/frequency offsets. On real hardware (an AD9363-based SDR at 915 MHz), the modem delivered **0 bit errors out of 2,000**.

![System block diagram](docs/block_diagram.svg)

---

## Contents

1. [Modem design and baseline performance](#1-modem-design-and-baseline-performance)
2. [Timing recovery: Gardner loop](#2-timing-recovery-gardner-loop)
3. [Carrier recovery: Costas loop](#3-carrier-recovery-costas-loop)
4. [Hardware results](#4-hardware-results)
5. [Limitations and future work](#5-limitations-and-future-work)
6. [Repository layout and how to run](#6-repository-layout-and-how-to-run)

---

## 1. Modem design and baseline performance

| Parameter | Value |
|---|---|
| Modulation | QPSK, Gray coded, unit symbol energy |
| Samples per symbol | 8 |
| Pulse shape | Root-raised cosine, $\beta = 0.35$, 10-symbol span (81 taps) |
| Receiver filter | Matched filter (same RRC taps) |
| Channel model | AWGN, scaled by $E_b/N_0$ |

**Pulse shaping.** Each symbol is upsampled and shaped by an RRC filter. The receiver applies the same filter, so the combined response is a raised cosine, which has zero intersymbol interference at the sampling instants and maximizes SNR at the decision point. The RRC filter was built directly from its closed-form expression, including the two special cases where the formula divides by zero ($t = 0$ and $|t| = 1/(4\beta)$). Convolving the filter with itself leaves residual ISI of about 0.006 at neighboring symbol instants, from truncating the filter to 10 symbols.

![Eye diagrams](figures/eye_diagrams.png)
*Noiseless eye diagrams. Left: transmit filter only, which isn't zero-ISI on its own. Right: after the matched filter, every trace passes through the same two levels at the sampling instants (zero ISI).*

**BER vs. theory.** With perfect synchronization, simulated BER matches the theoretical QPSK curve, $`P_b = \tfrac{1}{2}\,\mathrm{erfc}\!\left(\sqrt{E_b/N_0}\right)`$:

| $E_b/N_0$ (dB) | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|---|
| Simulated | 7.86e-2 | 5.68e-2 | 3.86e-2 | 2.25e-2 | 1.27e-2 | 5.95e-3 | 2.57e-3 | 7.3e-4 | 1.8e-4 |
| Theory | 7.86e-2 | 5.63e-2 | 3.75e-2 | 2.29e-2 | 1.25e-2 | 5.95e-3 | 2.39e-3 | 7.7e-4 | 1.9e-4 |

![BER vs theory](figures/ber_vs_theory.png)

**A debugging note.** An early version sampled the matched filter output one sample late (index 81 instead of 80). Without noise it still decoded perfectly, but at 6 dB the BER was 6.3e-3 instead of 2.4e-3. I isolated it by passing the noise and the clean signal through the receiver separately: both had exactly the expected power, which pointed to the sampling index rather than the noise model. That one-sample error turned out to be a preview of why timing recovery matters.

---

## 2. Timing recovery: Gardner loop

![Tracking loop structure](docs/tracking_loop.svg)

**The problem.** A real receiver doesn't know where symbol peaks fall. With a fixed sampling point, BER at 6 dB degrades quickly as the timing offset grows:

| Timing offset (samples) | 0 | 1 | 2 | 4 (half a symbol) |
|---|---|---|---|---|
| BER | 2.6e-3 | 6.5e-3 | 3.2e-2 | 0.25 |

Fractional delays were generated with an FFT-based phase ramp (Fourier shift theorem), verified against `np.roll` to about $10^{-15}$.

![BER vs timing offset](figures/ber_vs_timing_offset.png)

**The detector.** The Gardner timing error detector uses one on-time sample and one midpoint sample per symbol:

```math
e_k = \mathrm{Re}\left\lbrace y^{\ast}_{k-1/2}\,\left(y_k - y_{k-1}\right) \right\rbrace
```

It needs no knowledge of the data and is insensitive to carrier phase, so it can run before carrier recovery. Its measured S-curve crosses zero at the correct timing with a slope of about $-0.13$ per sample, peaks at about $\pm 0.17$ at $\pm 2$ samples, and has an unstable zero crossing at half a symbol.

![Gardner S-curve](figures/gardner_s_curve.png)

**Closing the loop.** The loop interpolates (linearly) at a fractional timing estimate $t$, computes the Gardner error, and updates $t$ through a proportional-integral (PI) loop filter. The proportional gain sets a tradeoff between lock time and jitter:

| $K_p$ | Lock time (symbols) | Timing jitter (samples) | BER at 6 dB |
|---|---|---|---|
| 0.4 | ~50 | 0.30 | 3.03e-3 |
| 0.1 | ~200 | 0.13 | 2.74e-3 |
| 0.03 | ~800 | 0.07 | 2.69e-3 |

Lock time scales as $1/K_p$ and jitter roughly as $\sqrt{K_p}$, as expected for a first-order loop in noise. For $K_p \le 0.1$, BER is within statistical noise of a receiver with perfect timing (2.57e-3 in the same run); $K_p = 0.4$ pays a visible penalty. I chose $K_p = 0.1$: no measurable BER loss, with 4× faster lock than $K_p = 0.03$.

![Gain comparison](figures/gardner_gain_comparison.png)

**Verification.** With an unknown 2.3-sample delay, the loop's BER sits on the theory curve from 0 to 8 dB, while fixed timing hits an error floor (about 160× worse at 8 dB). Timing jitter falls from about 0.30 samples at 0 dB to about 0.11 at 8 dB.

![BER with timing loop](figures/ber_with_timing_loop.png)

**Clock drift and the integrator.** Independent radios have independent clocks, so the timing slides steadily. I simulated a sample-rate offset by resampling the waveform (positions $n(1+\varepsilon) - \tau_0$). At 500 ppm:

| $K_i$ | Mean lag (samples) | Tracking jitter (samples) | BER at 6 dB |
|---|---|---|---|
| 0 | 0.42 | 0.15 | 3.07e-3 |
| 0.005 | 0.10 | 0.31 | 2.87e-3 |
| 0.01 | 0.11 | 0.43 | 3.16e-3 |

A proportional-only loop must sit behind a moving target to generate a steady correction; the integrator learns the drift rate and removes that lag. Raising $K_i$ further didn't reduce the remaining ~0.1-sample bias but did add jitter, so the final timing settings are $K_p = 0.1$ and $K_i = 0.005$. (The true offset used as the reference includes the drift that builds up across the transmit filter delay, so the lag isn't overstated.)

![Drift tracking](figures/drift_tracking.png)

---

## 3. Carrier recovery: Costas loop

**The problem.** Transmitter and receiver oscillators never match exactly. A fixed phase offset rotates the constellation; a frequency offset makes it spin. At 6 dB, after timing recovery:

| Impairment | BER |
|---|---|
| None | 2.80e-3 |
| 30° phase offset | 7.77e-2 |
| 30° + frequency offset ($10^{-5}$ cycles/sample) | 0.506 |

![Rotation impairments](figures/rotation_impairments.png)
*The timing loop still works in all three cases: clouds stay tight and the ring has an empty center. Only the angle is wrong.*

**The detector.** For QPSK, the Costas error is

```math
e = \mathrm{sgn}(I)\,Q - \mathrm{sgn}(Q)\,I
```

Its measured S-curve closely follows $0.43 \sin(4\theta)$: zero at the correct phase and stable lock points every 90°. That 90° periodicity is the inherent QPSK phase ambiguity. Near lock the measured slope is about 1.3 per radian, below the 1.7 a pure sine would give, because noise flattens the curve where decisions are uncertain. 

![Costas S-curve](figures/costas_s_curve.png)

**Fixed phase offset.** The loop multiplies each symbol by $e^{-j\theta}$ and updates $\theta$ through the same PI structure as the timing loop. With $K_p = 0.03$, it locked onto the 30° offset within about 60 symbols and restored BER to 3.2e-3, close to the 2.8e-3 of the unrotated case (a separate noise draw, plus a little phase jitter from the loop).

![Costas phase lock](figures/costas_phase_lock.png)

**Frequency offset.** A frequency offset produces a phase ramp, the carrier equivalent of clock drift:

| Offset (cycles/sample) | $K_i$ | Mean lag | BER |
|---|---|---|---|
| $10^{-5}$ | 0 | 0.76° | 3.02e-3 |
| $10^{-5}$ | 0.0005 | 0.03° | 3.18e-3 |
| $10^{-4}$ | 0 | 7.37° | 4.69e-3 |
| $10^{-4}$ | 0.0005 | 0.03° | 3.18e-3 |

The proportional-only lag scaled tenfold with a tenfold offset, as predicted, and the integrator removed it. Final carrier settings: $K_p = 0.03$ and $K_i = 0.0005$.

![Costas frequency tracking](figures/costas_frequency_tracking.png)

---

## 4. Hardware results

![Hardware setup](docs/hardware_setup.svg)

**RF chain check.** A 100 kHz offset tone transmitted from TX1 and received on RX1 through a 20 dB attenuator appeared exactly at +100 kHz, about 75 dB above the noise floor. The I/Q image at −100 kHz sits about 38 dB below the tone, plus a small LO-leakage bump at 0 Hz.

![Tone spectrum](figures/hw_tone_spectrum.png)

**QPSK over real hardware.** I transmitted 1,000 QPSK symbols in cyclic mode (with the filter tail folded back onto the start so the loop is seamless) and processed a captured buffer offline. Synchronization was done with block (non-loop) methods:

1. **Timing:** matched-filter, then pick the sampling offset (of 8) with the highest average power (offset 3).
2. **Phase:** 4th-power estimator, $`\hat\theta = \tfrac{1}{4}\angle\left(-\sum_k y_k^4\right)`$, which strips the QPSK data (estimated rotation 37.8°).
3. **Frame start and 90° ambiguity:** correlate against the transmitted symbols over all cyclic shifts. The correct shift (635) produced a peak of 999.4 (out of a possible 1,000) against a background around 30, and the peak's angle (90.05°) resolved the quarter-turn ambiguity.

**Result: 0 bit errors out of 2,000.** The tight clusters show some I/Q imbalance but a high SNR.

![Timing offset search](figures/hw_timing_offsets.png)
![Corrected constellation](figures/hw_constellation.png)
![Correlation peak](figures/hw_correlation.png)

---

## 5. Limitations and future work

- **Loops on hardware:** the hardware run used block synchronization methods. The Gardner and Costas loops were verified in simulation; running them on captured hardware data is the natural next step.
- **Combined impairments:** each loop was tested against its own impairment. A joint test (delay, drift, phase and frequency offset, and noise together) remains to be done.
- **Frame synchronization:** replace the brute-force correlation search with a known preamble, which also resolves the 90° ambiguity.
- **Independent receiver:** transmit from the SDR and receive on a separate RTL-SDR for a real clock and frequency mismatch. That requires coarse frequency correction (for example a 4th-power FFT estimate) before the Costas loop.
- **Interpolation:** a residual timing bias of about 0.1 samples may come from linear interpolation; a cubic (Farrow) interpolator would test this.
- **Error correction:** add a convolutional code with Viterbi decoding and measure coding gain.

---

## 6. Repository layout and how to run

```
Code/
├── modem.py               Reusable DSP functions
├── Protocol.ipynb         Simulation: modem, BER, timing and carrier recovery
├── hardware_tests.ipynb   SDR bring-up: tone transmit/receive test
└── qpsk_hardware.ipynb    QPSK over real hardware, synchronization, bit check
docs/                      Diagrams
figures/                   Result plots
```

**`modem.py` functions:** `RRC`, `mapper`, `demapper`, `bit_error_rate`, `add_noise`, `fractional_delay`, `add_clock_drift`, `add_rotation`, `fixed_timing_ber`, `interpolator`, `gardner_timing_loop`, `costas_error`, `costas_loop`.

**Requirements:** Python 3, NumPy, SciPy, Matplotlib, Jupyter. The hardware notebooks also need `pyadi-iio` (libiio) and a Pluto-compatible SDR. The [radioconda](https://github.com/ryanvolz/radioconda) distribution includes everything.

**Run:** open `Code/Protocol.ipynb` and run all cells (about 30 seconds); every simulation figure is saved to `figures/`. The hardware notebooks connect to the SDR at `ip:192.168.2.1` and save the `hw_*` figures.
