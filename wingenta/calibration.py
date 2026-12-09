"""Measure round-trip delay with a short acoustic or wired loopback probe."""

import numpy as np
from scipy.signal import chirp, correlate

from .inference import SAMPLE_RATE
from .live import _select_device, _wasapi, audio_device_errors


def detect_delay(samples, probe, emitted_at, maximum_lag):
    """Find the strongest normalized, polarity-independent probe match."""
    captured = samples[emitted_at : emitted_at + maximum_lag + len(probe)]
    correlation = correlate(captured, probe, mode="valid", method="fft")
    energy = np.concatenate(([0.0], np.cumsum(np.square(captured), dtype=np.float64)))
    power = (energy[len(probe):] - energy[:-len(probe)]) * np.dot(probe, probe)
    strength = np.abs(correlation) / np.sqrt(np.maximum(power, 1e-12))
    index = int(np.argmax(strength))
    if strength[index] < 0.25:
        return None
    return index


def measure_loopback(input_device, output_device, log=print):
    import sounddevice as sd

    duration = 0.05
    t = np.arange(round(duration * SAMPLE_RATE)) / SAMPLE_RATE
    probe = (0.07 * chirp(t, f0=600, f1=3_600, t1=duration) * np.hanning(len(t))).astype(np.float32)
    positions = (SAMPLE_RATE // 4, 3 * SAMPLE_RATE // 4)
    output_signal = np.zeros((SAMPLE_RATE * 5 // 4, 1), dtype=np.float32)
    for position in positions:
        output_signal[position : position + len(probe), 0] = probe
    captured = np.zeros(len(output_signal), dtype=np.float32)
    cursor = 0
    glitches = 0

    def callback(indata, outdata, frames, _times, status):
        nonlocal cursor, glitches
        count = min(frames, len(captured) - cursor)
        captured[cursor : cursor + count] = indata[:count, 0]
        outdata[:count] = output_signal[cursor : cursor + count]
        outdata[count:].fill(0)
        cursor += count
        glitches += bool(status)
        if cursor == len(captured):
            raise sd.CallbackStop

    _, host = _wasapi(sd)
    mic = _select_device(sd, host, input_device, "input", 1)
    output = _select_device(sd, host, output_device, "output", 2)
    settings = sd.WasapiSettings(auto_convert=True)
    log(f"Measuring {output[1]} -> {mic[1]} with two quiet chirps", flush=True)
    with audio_device_errors(mic=mic, output=output):
        with sd.Stream(
            device=(mic[0], output[0]), channels=(1, 2), dtype="float32", samplerate=SAMPLE_RATE,
            latency="low", extra_settings=(settings, settings), callback=callback,
        ) as stream:
            reported = sum(stream.latency)
            sd.sleep(1_500)
    if cursor != len(captured) or glitches:
        raise RuntimeError("Audio dropped during the calibration. Try again with the devices idle.")

    delays = [detect_delay(captured, probe, position, SAMPLE_RATE // 3) for position in positions]
    if any(delay is None for delay in delays) or abs(delays[0] - delays[1]) > SAMPLE_RATE // 100:
        raise RuntimeError("Could not match both chirps. Hold a headphone cup close to the mic or connect a loopback cable.")
    measured = sum(delays) / (SAMPLE_RATE * len(delays))
    return measured * 1_000, reported * 1_000


def calibrate(args):
    measured, reported = measure_loopback(args.input_device, args.output_device)
    adjustment = reported - measured
    print(f"Measured loopback {measured:.1f} ms | reported device buffers {reported:.1f} ms")
    if -150 <= adjustment <= 150:
        print(f"Use --alignment-ms {adjustment:.1f} with the same devices for live accompaniment.")
    else:
        print("This device pair needs an adjustment outside the supported live range.")
