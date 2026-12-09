"""Exercise Google's published MRT3 graph without modifying the upstream backend."""

import argparse
import logging
import os
from pathlib import Path
import site
import sys
from time import perf_counter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--prompt", default="warm upright bass")
    parser.add_argument("--role", default="bass")
    parser.add_argument("--device", choices=("gpu", "cpu"), default="gpu")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")

    # Python's extension loader does not search PATH for these wheel DLLs.
    dll_handles = []
    if sys.platform == "win32":
        dll_dirs = {
            dll.parent
            for package_dir in site.getsitepackages()
            for package in ("mlx", "nvidia")
            for dll in (Path(package_dir) / package).rglob("*.dll")
        }
        dll_handles = [os.add_dll_directory(str(path)) for path in sorted(dll_dirs)]

    import mlx.core as mx
    import numpy as np
    from magenta_rt import MagentaRTA2AMlxfn, audio, paths
    from magenta_rt.config import ROLE_NAMES
    from magenta_rt.mlx.spectrostream.encode import FRAME_SAMPLES, SAMPLE_RATE, load_audio

    if args.role not in ROLE_NAMES:
        parser.error(f"--role must be one of {', '.join(ROLE_NAMES)}")

    mx.set_default_device(mx.gpu if args.device == "gpu" else mx.cpu)
    print(f"MLX device: {mx.default_device()}", flush=True)
    paths.set_magenta_home(args.assets.resolve())
    samples = load_audio(args.input)
    if samples.shape[1] != 2:
        parser.error("input must be mono or stereo")
    if len(samples) < 2 * FRAME_SAMPLES:
        parser.error("input must contain at least two 40 ms frames")

    started = perf_counter()
    print("Loading and warming up the published MRT3 graph", flush=True)
    model = MagentaRTA2AMlxfn(
        size="mrt3_base",
        temperature=1.0,
        top_k=30,
        cfg_scales={"musiccoca": 1.4, "audio": 0.6, "role": 3.6},
    )
    print(f"Load and model warm-up: {perf_counter() - started:.3f} s", flush=True)
    style = model.tokenize_style(model.embed_style(args.prompt, use_mapper=True))

    frames = []
    frame_times = []
    state = None
    for start in range(0, len(samples), FRAME_SAMPLES):
        chunk = audio.Waveform(samples[start : start + FRAME_SAMPLES], SAMPLE_RATE)
        started = perf_counter()
        generated, state = model.generate(chunk, style=style, role=args.role, state=state)
        elapsed = perf_counter() - started
        if len(generated.samples):
            frames.append(generated.samples)
            frame_times.append(elapsed)

    accompaniment = np.concatenate(frames)
    expected = (len(samples) // FRAME_SAMPLES - 1) * FRAME_SAMPLES
    if accompaniment.shape != (expected, 2) or not np.isfinite(accompaniment).all():
        raise RuntimeError(f"Invalid waveform shape or samples: {accompaniment.shape}")
    rms = float(np.sqrt(np.mean(accompaniment**2)))
    if rms == 0:
        raise RuntimeError("MRT3 returned a silent waveform")

    output = audio.Waveform(accompaniment, SAMPLE_RATE)
    output.write(args.output)
    p50, p95, p99 = 1000 * np.percentile(frame_times, [50, 95, 99])
    print(f"Wrote {output.seconds:.2f} s, {len(frames)} frames, RMS {rms:.5f}", flush=True)
    print(f"Frame time p50/p95/p99: {p50:.2f}/{p95:.2f}/{p99:.2f} ms", flush=True)
    print(f"RTF (output-producing calls): {sum(frame_times) / output.seconds:.3f}", flush=True)
    print(f"MLX peak allocator memory: {mx.get_peak_memory() / (1024**3):.2f} GiB", flush=True)

    # Keep the DLL directories registered for the lifetime of this probe.
    return dll_handles


if __name__ == "__main__":
    dll_handles = main()
