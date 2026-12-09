"""Generate MRT3 accompaniment from a recording or a Windows microphone."""

import argparse
from math import gcd
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf

from .inference import (
    COMMUNITY_REVISION, FRAME_SAMPLES, LATENCY_FRAMES, MODEL_REVISION, ROLE_NAMES,
    SAMPLE_RATE, Controls, InferenceWorker,
)


def read_audio(path):
    samples, rate = sf.read(path, dtype="float32", always_2d=True)
    if len(samples) == 0 or samples.shape[1] not in (1, 2) or not np.isfinite(samples).all():
        raise ValueError("Input must contain finite mono or stereo audio")
    if rate != SAMPLE_RATE:
        divisor = gcd(rate, SAMPLE_RATE)
        samples = resample_poly(samples, SAMPLE_RATE // divisor, rate // divisor, axis=0)
    if samples.shape[1] == 1:
        samples = np.repeat(samples, 2, axis=1)
    return samples


def start_session(args):
    controls = Controls(
        prompt=args.prompt, role=None if args.role == "masked" else args.role,
        temperature=args.temperature, top_k=args.top_k, cfg_style=args.cfg_style,
        cfg_audio=args.cfg_audio, cfg_role=args.cfg_role, coherence=args.coherence,
    )
    print("Loading MRT3 weights", flush=True)
    worker = InferenceWorker(args.assets, args.community)
    print(f"{worker.backend} on {worker.device}", flush=True)
    print(f"Model {MODEL_REVISION} | engine {COMMUNITY_REVISION}", flush=True)
    encoder = "rolling window" if args.window_encoder else "incremental"
    execution = "eager" if args.eager else "CUDA graph"
    print(f"SpectroStream {encoder} encoder | {execution}", flush=True)
    prepared = worker.prepare_controls(controls)
    session = worker.start_session(
        prepared, seed=args.seed, use_graph=not args.eager,
        window_encoder=args.window_encoder, profile=args.profile, mono_input=args.command == "live",
    )
    print(f"Model load {worker.load_seconds:.2f} s | warm-up {session.warmup_seconds:.2f} s", flush=True)
    return session, worker, prepared


def render(args):
    if args.output.suffix.lower() != ".wav":
        raise ValueError("The output filename must end in .wav")
    if args.input.resolve() == args.output.resolve() or (
        args.output.exists() and args.input.exists() and args.output.samefile(args.input)
    ):
        raise ValueError("Choose an output file different from the input")
    samples = read_audio(args.input)
    session, worker, _ = start_session(args)

    started = perf_counter()
    startup = LATENCY_FRAMES * FRAME_SAMPLES
    rendered = []
    for start in range(0, len(samples), FRAME_SAMPLES):
        rendered.append(session.process(samples[start : start + FRAME_SAMPLES]))
    rendered.append(session.finish())
    elapsed = perf_counter() - started
    output = np.concatenate(rendered)[startup:]
    if output.shape != samples.shape or not np.isfinite(output).all():
        raise RuntimeError(f"MRT3 returned invalid output with shape {output.shape}")
    with NamedTemporaryFile(dir=args.output.parent, suffix=".wav", delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        sf.write(temporary_path, output, SAMPLE_RATE, subtype="PCM_16")
        temporary_path.replace(args.output)
    finally:
        temporary_path.unlink(missing_ok=True)

    duration = len(output) / SAMPLE_RATE
    p50, p95, p99 = 1_000 * np.percentile(session.frame_seconds, (50, 95, 99))
    memory = worker.memory_mib()
    print(f"Wrote {duration:.3f} s of 48 kHz stereo to {args.output}")
    print(f"First output {session.first_output_seconds * 1_000:.1f} ms | render RTF {elapsed / duration:.3f}")
    print(f"Frame p50/p95/p99 {p50:.2f}/{p95:.2f}/{p99:.2f} ms")
    if args.profile:
        for name, times in session.stage_ms.items():
            print(f"{name.capitalize()} p50/p95 {np.median(times):.2f}/{np.percentile(times, 95):.2f} ms")
    print(f"GPU memory {memory['allocated']:.0f} MiB allocated | {memory['reserved']:.0f} MiB reserved"
          f" | {memory['peak_allocated']:.0f} MiB peak allocation")


def _data_dir():
    return Path(os.environ.get("LOCALAPPDATA", Path.home() / ".local" / "share")) / "Wingenta"


def _model_options(command):
    data = _data_dir()
    command.add_argument("--assets", type=Path, default=os.environ.get("WINGENTA_ASSETS", data / "assets" / "magenta-rt-v3"))
    command.add_argument("--community", type=Path, default=os.environ.get("WINGENTA_COMMUNITY", data / "community"))
    command.add_argument("--prompt")
    command.add_argument("--role", choices=("masked", *ROLE_NAMES))
    command.add_argument("--temperature", type=float, default=1.0)
    command.add_argument("--top-k", type=int, default=30)
    command.add_argument("--cfg-style", type=float, default=1.4)
    command.add_argument("--cfg-audio", type=float, default=0.6)
    command.add_argument("--cfg-role", type=float, default=3.6)
    command.add_argument("--coherence", type=float, default=1.0,
                         help="How much MRT3 follows its own output history, 0 to 1 [default 1]")
    command.add_argument("--seed", type=int, default=0)
    command.add_argument("--window-encoder", action="store_true", help="Use the reference rolling-window encoder")


def _device_options(command):
    command.add_argument("--input-device", help="WASAPI capture device ID or name")
    command.add_argument("--output-device", help="WASAPI stereo output ID or name")


def _studio(args):
    from .studio import StudioApp

    StudioApp(args, _data_dir()).run()


def main(argv=None):
    from .calibration import calibrate
    from .live import DEFAULT_GATE_DB, DEFAULT_HOLD_SECONDS, list_devices, run_live

    parser = argparse.ArgumentParser(prog="wingenta", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    file_render = commands.add_parser("render", help="Generate accompaniment from a mono or stereo file")
    _model_options(file_render)
    file_render.add_argument("input", type=Path)
    file_render.add_argument("output", type=Path)
    file_render.add_argument("--eager", action="store_true", help="Run without CUDA graph capture")
    file_render.add_argument("--profile", action="store_true", help="Collect CUDA timing for each model stage")
    file_render.set_defaults(prompt="", role="masked", handler=render)

    live = commands.add_parser("live", help="Accompany a microphone through Windows WASAPI")
    _model_options(live)
    _device_options(live)
    live.add_argument("--gain", type=float, default=0.5, help="Accompaniment volume from 0 to 1 [default 0.5]")
    live.add_argument("--mic-gain-db", type=float, default=0, help="Mic boost in dB [default 0]")
    live.add_argument("--gate-db", type=float, default=DEFAULT_GATE_DB,
                      help="Mic level required to play [default -48 dBFS, -120 disables]")
    live.add_argument("--hold-seconds", type=float, default=DEFAULT_HOLD_SECONDS,
                      help="Keep accompanying this long after the mic goes quiet [default 3 s]")
    live.add_argument("--alignment-ms", type=float, default=0, help="Positive values delay the accompaniment")
    live.add_argument("--buffer-ms", type=float, default=0, help="Add 0 to 160 ms of playback headroom for brief stalls")
    live.add_argument("--duration", type=float, help="Stop after this many seconds")
    live.set_defaults(prompt=os.environ.get("WINGENTA_LIVE_PROMPT") or "warm upright bass",
                      role=(os.environ.get("WINGENTA_LIVE_ROLE") or "bass").strip().lower(),
                      eager=False, profile=False,
                      handler=lambda args: run_live(args, start_session))

    studio = commands.add_parser("studio", help="Open the full-screen live accompaniment studio")
    _model_options(studio)
    _device_options(studio)
    studio.set_defaults(temperature=None, top_k=None, cfg_style=None, cfg_audio=None,
                        cfg_role=None, coherence=None, handler=_studio)

    devices = commands.add_parser("devices", help="List Windows WASAPI input and output devices")
    devices.set_defaults(handler=lambda _: list_devices())
    calibration = commands.add_parser("calibrate", help="Measure audio round-trip delay using a loopback")
    _device_options(calibration)
    calibration.set_defaults(handler=calibrate)
    args = parser.parse_args(argv)
    try:
        args.handler(args)
    except KeyboardInterrupt:
        print("\nStopped.", file=sys.stderr)
        return 130
    except (OSError, ValueError, RuntimeError) as error:
        print(f"wingenta: {error}", file=sys.stderr)
        return 1
    return 0
