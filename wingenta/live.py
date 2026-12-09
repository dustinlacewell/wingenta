"""Run Wingenta with a Windows WASAPI microphone and headphone output."""

from collections import deque
from contextlib import closing, contextmanager
from dataclasses import dataclass, replace
import math
import sys
from time import perf_counter, sleep

import numpy as np

from ._duplex import DuplexBridge, playout_offset
from .inference import FRAME_SAMPLES, LATENCY_FRAMES, SAMPLE_RATE

TRAINED_LOOKAHEAD_FRAMES = 8
DEFAULT_GATE_DB = -48.0
DEFAULT_HOLD_SECONDS = 3.0
GATE_ATTACK_FRAMES = 2
PA_INVALID_DEVICE = -9996


class AudioDeviceError(RuntimeError):
    def __init__(self, message, direction=None):
        super().__init__(message)
        self.direction = direction


@dataclass(frozen=True)
class LiveMix:
    gain: float = 0.5
    mic_gain_db: float = 0.0
    gate_db: float = DEFAULT_GATE_DB
    hold_seconds: float = DEFAULT_HOLD_SECONDS
    alignment_ms: float = 0.0
    buffer_ms: float = 0.0

    def __post_init__(self):
        if not 0 <= self.gain <= 1 or not -24 <= self.mic_gain_db <= 30:
            raise ValueError("Output gain must be 0 to 1 and mic gain must be -24 to 30 dB")
        if not -150 <= self.alignment_ms <= 150:
            raise ValueError("Alignment adjustment must be -150 to 150 ms")
        if not 0 <= self.buffer_ms <= 160:
            raise ValueError("Extra playback buffer must be 0 to 160 ms")
        if not -120 <= self.gate_db <= 0:
            raise ValueError("Mic gate must be -120 to 0 dBFS")
        if not math.isfinite(self.hold_seconds) or self.hold_seconds < 0:
            raise ValueError("Mic hold must be a finite, nonnegative number of seconds")


class MicGate:
    """Start on sustained input and leave room for short breaths between notes."""

    def __init__(self, threshold_db, hold_seconds=DEFAULT_HOLD_SECONDS):
        self.active = threshold_db <= -120
        self._loud_frames = 0
        self._quiet_frames = 0
        self.configure(threshold_db, hold_seconds)

    def configure(self, threshold_db, hold_seconds):
        self.threshold_db = threshold_db
        self._hold_samples = hold_seconds * SAMPLE_RATE

    def observe(self, level_db):
        if level_db >= self.threshold_db:
            self._quiet_frames = 0
            if not self.active:
                self._loud_frames += 1
                self.active = self._loud_frames >= GATE_ATTACK_FRAMES
        else:
            self._loud_frames = 0
            if self.active:
                self._quiet_frames += 1
                self.active = self._quiet_frames * FRAME_SAMPLES < self._hold_samples
        return self.active


def _wasapi(sd):
    for host_index, host in enumerate(sd.query_hostapis()):
        if host["name"] == "Windows WASAPI":
            return host_index, host
    raise RuntimeError("Windows WASAPI is unavailable in this PortAudio installation")


@contextmanager
def wasapi_thread():
    """Initialize COM on the worker that opens, starts and closes WASAPI streams."""
    if sys.platform != "win32":
        yield
        return
    from ctypes import windll

    ole = windll.ole32
    result = ole.CoInitializeEx(None, 0)  # COINIT_MULTITHREADED
    if result < 0 and result & 0xFFFFFFFF != 0x80010106:  # RPC_E_CHANGED_MODE
        raise RuntimeError(f"Cannot initialize Windows audio COM (0x{result & 0xFFFFFFFF:08X})")
    try:
        yield
    finally:
        if result >= 0:
            ole.CoUninitialize()


def list_devices():
    import sounddevice as sd

    try:
        _, host = _wasapi(sd)
        for index in host["devices"]:
            device = sd.query_devices(index)
            direction = "mic" if device["max_input_channels"] else "output"
            default = index in (host["default_input_device"], host["default_output_device"])
            print(f"{index:>3}  {direction:<6}  {device['name']}{' (default)' if default else ''}")
    except sd.PortAudioError as error:
        raise RuntimeError(f"Cannot list WASAPI devices: {error}") from error


def wasapi_options(direction, channels):
    import sounddevice as sd

    _, host = _wasapi(sd)
    devices = [(index, sd.query_devices(index)) for index in host["devices"]]
    return [(f"{device['name']} [{index}]", str(index)) for index, device in devices
            if device[f"max_{direction}_channels"] >= channels]


def _select_device(sd, host, selection, direction, channels):
    default = host[f"default_{direction}_device"]
    candidates = []
    for index in host["devices"]:
        device = sd.query_devices(index)
        if device[f"max_{direction}_channels"] < channels:
            continue
        if selection is None:
            match = index == default
        elif selection.isdecimal():
            match = index == int(selection)
        else:
            match = selection.casefold() in device["name"].casefold()
        if match:
            candidates.append((index, device["name"]))
    if len(candidates) != 1:
        name = selection if selection is not None else "Windows default"
        reason = "matches multiple devices" if candidates else "is unavailable"
        raise AudioDeviceError(f"WASAPI {direction} {name!r} {reason}. Choose another device.", direction)
    return candidates[0]


def resolve_live_devices(input_device, output_device):
    import sounddevice as sd

    _, host = _wasapi(sd)
    mic = _select_device(sd, host, input_device, "input", 1)
    output = _select_device(sd, host, output_device, "output", 2)
    settings = sd.WasapiSettings(auto_convert=True)
    with audio_device_errors(mic=mic):
        sd.check_input_settings(device=mic[0], channels=1, dtype="float32", samplerate=SAMPLE_RATE,
                                extra_settings=settings)
    with audio_device_errors(output=output):
        sd.check_output_settings(device=output[0], channels=2, dtype="float32", samplerate=SAMPLE_RATE,
                                 extra_settings=settings)
    return mic, output


@contextmanager
def audio_device_errors(*, mic=None, output=None):
    """Name the endpoint PortAudio could not open, when it can be isolated."""
    import sounddevice as sd

    try:
        yield
    except sd.PortAudioError as error:
        devices = {direction: device for direction, device in (("input", mic), ("output", output)) if device is not None}
        invalid = error.args[1:2] == (PA_INVALID_DEVICE,)
        if invalid and mic is not None and output is not None:
            settings = sd.WasapiSettings(auto_convert=True)
            for direction, device, open_stream, channels in (
                ("output", output, sd.OutputStream, 2), ("input", mic, sd.InputStream, 1),
            ):
                try:
                    open_stream(device=device[0], channels=channels, samplerate=SAMPLE_RATE, dtype="float32",
                                latency="low", extra_settings=settings).close()
                except sd.PortAudioError:
                    devices = {direction: device}
                    break
        endpoints = " and ".join(f"{direction} {device[1]}" for direction, device in devices.items())
        direction = next(iter(devices)) if len(devices) == 1 else None
        if invalid:
            detail = "It may be disconnected or in exclusive use. Choose another device or release it and retry."
        else:
            detail = str(error)
        raise AudioDeviceError(f"Cannot open WASAPI {endpoints}. {detail}", direction) from error


@contextmanager
def open_live_stream(mic, output, *, start=True):
    import sounddevice as sd

    settings = sd.WasapiSettings(auto_convert=True)
    bridge = DuplexBridge()
    with audio_device_errors(mic=mic, output=output):
        with closing(sd.Stream(
            device=(mic[0], output[0]), channels=(1, 2), dtype="float32", samplerate=SAMPLE_RATE,
            latency="low", extra_settings=(settings, settings), callback=bridge.callback,
        )) as stream:
            try:
                if start:
                    stream.start()
                yield stream, bridge
            finally:
                stream.stop()


def _steer(controls, key):
    if key in ("[", "]"):
        delta = 0.1 if key == "]" else -0.1
        return replace(controls, cfg_audio=round(min(2, max(0, controls.cfg_audio + delta)), 1))
    if key in ("-", "+", "="):
        delta = -0.01 if key == "-" else 0.01
        return replace(controls, coherence=round(min(1, max(0, controls.coherence + delta)), 2))
    return controls


def _console_steering(session, prepared):
    if not sys.stdin.isatty():
        return None
    import msvcrt

    print("While playing: [ / ] adjust mic guidance, - / + adjust coherence.", flush=True)

    def poll():
        nonlocal prepared
        if not msvcrt.kbhit():
            return
        key = msvcrt.getwch()
        if key in ("\x00", "\xe0"):
            msvcrt.getwch()
            return
        controls = _steer(prepared.controls, key)
        if controls != prepared.controls:
            prepared = replace(prepared, controls=controls)
            session.set_controls(prepared)
            print(f"Mic guidance {controls.cfg_audio:g} | coherence {controls.coherence:.2f}", flush=True)

    return poll


def _run_stream(stream, bridge, session, *, mix, duration=None, poll=None,
                stopping=None, meter=None, on_input=None, ready=None, log=print):
    input_frame = np.empty((FRAME_SAMPLES, 1), dtype=np.float32)
    stereo = np.empty((FRAME_SAMPLES, 2), dtype=np.float32)
    silence = np.zeros_like(stereo)
    closing = np.zeros_like(stereo)
    fade_in = np.linspace(0, 1, 64, dtype=np.float32)[:, None]
    fade_out = 1 - fade_in
    previous_tail = np.zeros(2, dtype=np.float32)
    gate = MicGate(mix.gate_db, mix.hold_seconds)
    accompanying = gate.active and (ready is None or ready())
    mic_gain = 10 ** (mix.mic_gain_db / 20)
    frame_times = deque(maxlen=125)
    expected = None
    epoch = None
    driver_delay = sum(stream.latency)
    offset = playout_offset(
        driver_delay, mix.alignment_ms,
        content_lead_frames=TRAINED_LOOKAHEAD_FRAMES - LATENCY_FRAMES,
    )
    offset += round(mix.buffer_ms * SAMPLE_RATE / 1_000)
    priming = LATENCY_FRAMES
    fade_next = True
    skipped = 0
    resets = 0
    generated = 0
    peak_input = 0.0
    peak_audio = 0.0
    recent_mic_db = -120.0
    meter_in = meter_out = 0.0
    started = perf_counter()
    next_report = started + 5
    next_meter = started + 0.2
    log(f"Reported device buffers {1_000 * driver_delay:.1f} ms"
        f" | fixed playout offset {1_000 * offset / SAMPLE_RATE:.1f} ms", flush=True)

    def report(final=False):
        p95 = float(np.percentile(frame_times, 95)) if frame_times else 0.0
        heading = "Stopped" if final else "Playing" if accompanying else "Listening"
        log(f"{heading} | mic peak {recent_mic_db:.0f} dBFS | inference p95 {p95:.1f} ms"
            f" | missed playout {bridge.missed_samples * 1000 / SAMPLE_RATE:.1f} ms"
            f" | capture drops {bridge.capture_drops + skipped} | resets {resets}"
            f" | device flags {bridge.input_flags}/{bridge.output_flags}", flush=True)
        if final:
            log(f"{generated} accompaniment frames | {bridge.played_samples / SAMPLE_RATE:.2f} s output"
                f" | {bridge.late_frames} late frames | {bridge.output_drops} output drops"
                f" | mic peak {peak_input:.3f} | accompaniment peak {peak_audio:.3f}", flush=True)

    try:
        while stream.active:
            now = perf_counter()
            if stopping is not None and stopping():
                return
            if duration is not None and now - started >= duration:
                return
            if now >= next_report:
                report()
                next_report = now + 5
                recent_mic_db = -120.0
            if meter is not None and now >= next_meter:
                recent = np.asarray(frame_times)
                meter(dict(
                    playing=accompanying, waiting=ready is not None and not ready(), mic=meter_in, output=meter_out,
                    mean=float(recent.mean()) if recent.size else 0.0,
                    p95=float(np.percentile(recent, 95)) if recent.size else 0.0,
                    missed_ms=1000 * bridge.missed_samples / SAMPLE_RATE,
                    drops=bridge.capture_drops + skipped + bridge.late_frames + bridge.output_drops,
                    capture_drops=bridge.capture_drops + skipped,
                    late_frames=bridge.late_frames,
                    output_drops=bridge.output_drops,
                    device_errors=bridge.input_flags + bridge.output_flags,
                ))
                meter_in = meter_out = 0.0
                next_meter = now + 0.2
            ring = bridge.input
            # Keep queued blocks whose deadlines still leave one inference frame of lead time.
            skipped += ring.discard_before(bridge.position + FRAME_SAMPLES - offset)
            stamp = ring.take(input_frame)
            if stamp is None:
                sleep(0.001)
                continue
            if poll is not None:
                updated_mix = poll()
                if updated_mix is not None and updated_mix != mix:
                    mix = updated_mix
                    mic_gain = 10 ** (mix.mic_gain_db / 20)
                    gate.configure(mix.gate_db, mix.hold_seconds)
            position, generation = stamp
            if expected is not None and (position != expected or generation != epoch):
                session.reset()
                priming = LATENCY_FRAMES
                fade_next = True
                previous_tail.fill(0)
                resets += 1
            expected = position + FRAME_SAMPLES
            epoch = generation
            deadline = position + offset

            np.multiply(input_frame, mic_gain, out=input_frame)
            np.clip(input_frame, -1, 1, out=input_frame)
            input_peak = float(np.max(np.abs(input_frame)))
            meter_in = max(meter_in, input_peak)
            peak_input = max(peak_input, input_peak)
            mic_db = 20 * math.log10(max(1e-6, float(np.sqrt(np.mean(np.square(input_frame))))))
            if on_input is not None:
                on_input(input_frame[:, 0])
            recent_mic_db = max(recent_mic_db, mic_db)
            was_active = accompanying
            accompanying = gate.observe(mic_db) and (ready is None or ready())
            if not accompanying:
                if was_active:
                    session.reset()
                    priming = LATENCY_FRAMES
                    fade_next = True
                    np.multiply(fade_out, previous_tail, out=closing[:len(fade_out)])
                    bridge.queue_output(closing, deadline)
                    previous_tail.fill(0)
                    log("Listening for your next phrase.", flush=True)
                else:
                    bridge.queue_output(silence, deadline)
                continue
            if not was_active:
                log(f"Mic heard ({mic_db:.0f} dBFS). Accompanying.", flush=True)

            stereo[:] = input_frame
            begin = perf_counter()
            audio = session.process(stereo)
            frame_times.append((perf_counter() - begin) * 1_000)
            session.frame_seconds.clear()
            if priming:
                priming -= 1
                bridge.queue_output(silence, deadline)
                continue

            if not np.isfinite(audio).all():
                raise RuntimeError("The model returned invalid live audio")
            generated += 1
            peak_audio = max(peak_audio, float(np.max(np.abs(audio))))
            np.multiply(audio, mix.gain, out=audio)
            np.clip(audio, -1, 1, out=audio)
            meter_out = max(meter_out, float(np.max(np.abs(audio))))
            if fade_next:
                audio[:len(fade_in)] *= fade_in
                fade_next = False
            previous_tail[:] = audio[-1]
            bridge.queue_output(audio, deadline)
    except KeyboardInterrupt:
        return
    finally:
        report(final=True)
    raise RuntimeError("The WASAPI stream stopped. Check the mic and headphone connection.")


def run_live(args, start_session):
    import sounddevice as sd

    mix = LiveMix(args.gain, args.mic_gain_db, args.gate_db, args.hold_seconds, args.alignment_ms, args.buffer_ms)
    if args.duration is not None and (not math.isfinite(args.duration) or args.duration <= 0):
        raise ValueError("Duration must be a positive number of seconds")

    try:
        mic, output = resolve_live_devices(args.input_device, args.output_device)
        print(f"WASAPI {SAMPLE_RATE} Hz | {mic[1]} -> {output[1]}", flush=True)
        print(f"Style {ascii(args.prompt)} | role {args.role} | audio guidance {args.cfg_audio:g}"
              f" | coherence {args.coherence:g} | mic gate {args.gate_db:g} dBFS"
              f" | hold {args.hold_seconds:g} s", flush=True)
        with open_live_stream(mic, output, start=False) as (stream, bridge):
            session, _, prepared = start_session(args)
            stream.start()
            print("Listening. Hum into the mic. Press Ctrl+C to stop.", flush=True)
            _run_stream(stream, bridge, session, mix=mix, duration=args.duration,
                        poll=_console_steering(session, prepared))
    except sd.PortAudioError as error:
        raise RuntimeError(f"Cannot use the selected WASAPI devices: {error}") from error
