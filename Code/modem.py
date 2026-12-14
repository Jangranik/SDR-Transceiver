"""DSP building blocks for the QPSK modem: pulse shaping, mapping, channel
impairments, and timing (Gardner) and carrier (Costas) recovery loops.

Conventions used throughout:
    - Symbols have unit average energy.
    - Delays and timing offsets are in samples (fractions allowed).
    - Frequency offsets are in cycles per sample of whatever signal is passed in.
"""

import numpy as np


# ---------------------------------------------------------------------------
# Transmitter / receiver basics
# ---------------------------------------------------------------------------

def RRC(sps, roll_off, span):
    """Root-raised-cosine filter taps, normalized to unit energy.

    sps:      samples per symbol
    roll_off: excess bandwidth (beta), 0 < roll_off <= 1
    span:     filter length in symbols (use an even number); the filter has
              span * sps + 1 taps
    """
    half_span = span // 2
    time_axis = np.arange(-half_span * sps, half_span * sps + 1) / sps

    numerator = np.sin(np.pi * time_axis * (1 - roll_off)) + (
        4 * roll_off * time_axis * np.cos(np.pi * time_axis * (1 + roll_off)))
    denominator = np.pi * time_axis * (1 - (4 * roll_off * time_axis) ** 2)
    with np.errstate(divide='ignore', invalid='ignore'):
        rrc = numerator / denominator

    # The closed-form expression divides by zero at t = 0 and |t| = 1 / (4 * beta)
    rrc[np.isclose(time_axis, 0)] = 1 - roll_off + (4 * roll_off) / np.pi
    rrc[np.isclose(np.abs(time_axis), (1/(4 * roll_off)))] = (roll_off / np.sqrt(2)) * (
        (1 + 2 / np.pi) * np.sin(np.pi / (4 * roll_off)) + (1 - 2 / np.pi) * np.cos(np.pi / (4 * roll_off)))

    return rrc / np.sqrt(np.sum(rrc ** 2))


def mapper(bits):
    """Map bits to Gray-coded QPSK symbols with unit energy.

    Bits are taken in pairs: the first bit sets the sign of Q, the second
    the sign of I (bit 0 -> +1, bit 1 -> -1).
    """
    pairs = bits.reshape(-1, 2)
    signed_pairs = 1 - 2 * pairs
    pairs_left = signed_pairs[:, 0]
    pairs_right = signed_pairs[:, 1]

    return (pairs_right + 1j * pairs_left) / np.sqrt(2)


def demapper(mapped_symbols):
    """Hard-decision QPSK demapper, the inverse of mapper(). Returns a bit array."""
    real_nums = mapped_symbols.real
    imaginary_nums = mapped_symbols.imag

    first_bit = (imaginary_nums < 0).astype(int)
    second_bit = (real_nums < 0).astype(int)
    demapped = np.column_stack((first_bit, second_bit))
    demapped_bits = demapped.flatten()
    return demapped_bits


def bit_error_rate(rx_bits, tx_bits):
    """Fraction of bits that differ between two equal-length bit arrays."""
    return np.count_nonzero(rx_bits != tx_bits) / tx_bits.size


# ---------------------------------------------------------------------------
# Channel impairments
# ---------------------------------------------------------------------------

def add_noise(signal, ebn0_db, rng):
    """Add complex white Gaussian noise for a given Eb/N0 in dB.

    Assumes unit-energy QPSK symbols (2 bits per symbol) and a unit-energy
    pulse shape, so the noise variance is 1 / (2 * Eb/N0), split evenly
    between I and Q.
    """
    Ebn0_lin = 10 ** (ebn0_db / 10)
    variance = 1 / (2 * Ebn0_lin)
    stdev = np.sqrt(variance / 2)

    real_noise = stdev * rng.standard_normal(signal.size)
    imaginary_noise = stdev * rng.standard_normal(signal.size)
    noise = real_noise + 1j * imaginary_noise

    return signal + noise


def fractional_delay(waveform, tau):
    """Delay a waveform by tau samples (fractions allowed) with an FFT phase ramp.

    The delay is circular: samples pushed off the end wrap to the start.
    """
    n = len(waveform)
    x = np.fft.fft(waveform)
    f = np.fft.fftfreq(n)
    rotation = np.exp(-2j * np.pi * f * tau)
    x *= rotation
    return np.fft.ifft(x)


def add_clock_drift(waveform, eps, tau0):
    """Resample a waveform as if the receiver clock ran (1 + eps) times fast.

    eps:  fractional clock error (500e-6 = 500 ppm)
    tau0: starting delay in samples

    Output sample n is read from input position n * (1 + eps) - tau0, using
    linear interpolation, so the timing offset grows by eps samples per sample.
    """
    old_positions = np.arange(len(waveform))
    new_length = int(len(waveform) / (1 + eps))
    n = np.arange(new_length)
    new_positions = n * (1 + eps) - tau0

    drift_real = np.interp(new_positions, old_positions, waveform.real)
    drift_imag = np.interp(new_positions, old_positions, waveform.imag)
    return drift_real + 1j * drift_imag


def add_rotation(signal, f_offset, phi0):
    """Apply a carrier phase and frequency offset.

    f_offset: frequency offset in cycles per sample of `signal`
    phi0:     starting phase in DEGREES
    """
    n = np.arange(len(signal))
    rotation = np.exp(1j * (2 * np.pi * f_offset * n + np.radians(phi0)))

    return signal * rotation


# ---------------------------------------------------------------------------
# Fixed-timing receiver (baseline)
# ---------------------------------------------------------------------------

def fixed_timing_ber(tx_waveform, ebn0_db, taps, bits, sps, rng):
    """BER of a receiver that samples at a fixed, assumed-perfect instant.

    Adds noise, applies the matched filter, samples once per symbol starting
    at len(taps) - 1 (the combined TX + RX filter delay), and demaps.
    """
    num_symbols = bits.size // 2
    received = add_noise(tx_waveform, ebn0_db, rng)
    matched = np.convolve(received, taps)
    rx_symbols = matched[len(taps) - 1::sps][:num_symbols]
    return bit_error_rate(demapper(rx_symbols), bits)


# ---------------------------------------------------------------------------
# Timing recovery
# ---------------------------------------------------------------------------

def interpolator(waveform, position):
    """Linearly interpolate a waveform at a fractional sample position."""
    whole = int(np.floor(position))
    fraction = position - whole

    signal_value = (1 - fraction) * waveform[whole] + fraction * waveform[whole + 1]
    return signal_value


def gardner_timing_loop(mf, Kp, Ki, samples_per_symbol, start, symbol_count):
    """Recover symbol timing with a Gardner error detector and a PI loop filter.

    mf:           matched-filter output, sps samples per symbol
    Kp, Ki:       proportional and integral loop gains
    start:        sample index of the first nominal symbol (len(taps) - 1)
    symbol_count: number of symbols to recover

    Returns (recovered_symbols, timing_offsets). timing_offsets[k] is the
    loop's estimate of the timing offset, in samples, at symbol k + 1.
    """
    t = start
    prev_on = interpolator(mf, t - samples_per_symbol)
    integrator = 0
    recovered_symbols = []
    timing_offsets = []

    for k in range(symbol_count):
        on = interpolator(mf, t)
        mid = interpolator(mf, t - samples_per_symbol / 2)
        error = np.real(np.conj(mid) * (on - prev_on))
        integrator += Ki * error
        correction = Kp * error + integrator
        t += samples_per_symbol - correction
        recovered_symbols.append(on)
        timing_offset = t - start - (k + 1) * samples_per_symbol
        timing_offsets.append(timing_offset)
        prev_on = on

    return np.array(recovered_symbols), np.array(timing_offsets)


# ---------------------------------------------------------------------------
# Carrier recovery
# ---------------------------------------------------------------------------

def costas_error(symbols):
    """QPSK Costas phase error, sign(I) * Q - sign(Q) * I (about sin(4 * theta))."""
    return np.sign(symbols.real) * symbols.imag - np.sign(symbols.imag) * symbols.real


def costas_loop(symbols, Kp, Ki):
    """Track carrier phase on symbol-rate samples with a PI loop filter.

    Each symbol is de-rotated by the current estimate theta before the
    error is measured. Returns (recovered_symbols, theta_values), with
    theta in radians.
    """
    theta = 0
    integrator = 0
    recovered_symbols = []
    theta_values = []

    for s in symbols:
        recovered_symbol = s * np.exp(-1j * theta)
        error = costas_error(recovered_symbol)
        integrator += Ki * error
        theta += Kp * error + integrator

        recovered_symbols.append(recovered_symbol)
        theta_values.append(theta)

    return np.array(recovered_symbols), np.array(theta_values)
