import numpy as np

def RRC(sps, roll_off, span):
    half_span = span // 2
    time_axis = np.arange(-half_span * sps, half_span * sps + 1) / sps

    numerator = np.sin(np.pi * time_axis * (1 - roll_off)) + (
        4 * roll_off * time_axis * np.cos(np.pi * time_axis * (1 + roll_off)))
    denominator = np.pi * time_axis * (1 - (4 * roll_off * time_axis) ** 2)
    with np.errstate(divide='ignore', invalid='ignore'):
        rrc = numerator / denominator

    rrc[np.isclose(time_axis, 0)] = 1 - roll_off + (4 * roll_off) / np.pi
    rrc[np.isclose(np.abs(time_axis), (1/(4 * roll_off)))] = (roll_off / np.sqrt(2)) * (
        (1 + 2 / np.pi) * np.sin(np.pi / (4 * roll_off)) + (1 - 2 / np.pi) * np.cos(np.pi / (4 * roll_off)))

    return rrc / np.sqrt(np.sum(rrc ** 2))


def demapper(mapped_symbols):
    real_nums = mapped_symbols.real
    imaginary_nums = mapped_symbols.imag

    first_bit = (imaginary_nums < 0).astype(int)
    second_bit = (real_nums < 0).astype(int)
    demapped = np.column_stack((first_bit, second_bit))
    demapped_bits = demapped.flatten()
    return demapped_bits

def fractional_delay(waveform, tau):
    n = len(waveform)
    x = np.fft.fft(waveform)
    f = np.fft.fftfreq(n)
    rotation = np.exp(-2j * np.pi * f * tau)
    x *= rotation
    return np.fft.ifft(x)

def interpolator(waveform, position):
    whole = int(np.floor(position))
    fraction = position - whole

    signal_value = (1 - fraction) * waveform[whole] + fraction * waveform[whole + 1]
    return signal_value

def gardner_timing_loop(mf, Kp, Ki, samples_per_symbol, t, symbol_count):
    t0 = t
    prev_on = interpolator(mf, t-samples_per_symbol)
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
        timing_offset = t - t0 - (k + 1) * samples_per_symbol
        timing_offsets.append(timing_offset)
        prev_on = on

    return np.array(recovered_symbols), np.array(timing_offsets)

def add_noise(signal, ebn0_db, rng):
    Ebn0_lin = 10 ** (ebn0_db / 10)
    variance = 1 / (2 * Ebn0_lin)
    stdev = np.sqrt(variance / 2)
    
    real_noise = stdev * rng.standard_normal(signal.size)
    imaginary_noise = stdev * rng.standard_normal(signal.size)
    noise = real_noise + 1j * imaginary_noise

    return signal + noise

def add_rotation(signal, f_offset, phi0):
    n = np.arange(len(signal))
    rotation = np.exp(1j * (2 * np.pi * f_offset * n + np.radians(phi0)))
    
    return signal * rotation

def costas_error(symbols):
    return np.sign(symbols.real) * symbols.imag - np.sign(symbols.imag) * symbols.real

def costas_loop(symbols, Kp, Ki):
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