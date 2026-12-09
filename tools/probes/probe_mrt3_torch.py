"""Run the Magenta Community MRT3 engine against an offline WAV fixture."""

import argparse
from pathlib import Path
import sys
from time import perf_counter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--community", type=Path, required=True)
    parser.add_argument("--prompt", default="warm upright bass")
    parser.add_argument("--role", default="bass")
    parser.add_argument("--eager", action="store_true", help="Skip CUDA graph capture.")
    args = parser.parse_args()

    community = args.community.resolve()
    if not (community / "mrt3_torch" / "engine.py").is_file():
        parser.error("--community must point to the Magenta Community MRT3 checkout")
    sys.path.insert(0, str(community))

    import numpy as np
    import soundfile as sf
    import torch
    from magenta_rt.musiccoca import MusicCoCa
    from mrt3_torch.engine import A2AEngine, FRAME, ROLE_NAMES, SAMPLE_RATE, load_models

    if not torch.cuda.is_available():
        parser.error("this probe requires CUDA-enabled PyTorch and an available NVIDIA GPU")
    if args.role not in ROLE_NAMES:
        parser.error(f"--role must be one of {', '.join(ROLE_NAMES)}")
    samples, rate = sf.read(args.input, dtype="float32", always_2d=True)
    if rate != SAMPLE_RATE or samples.shape[1] != 2 or len(samples) < 3 * FRAME:
        parser.error("input must be 48 kHz stereo and contain at least three 40 ms frames")

    frame_count = len(samples) // FRAME
    chunks = samples[: frame_count * FRAME].reshape(frame_count, FRAME, 2)
    checkpoint = args.assets / "checkpoints" / "mrt3_base.safetensors"
    encoder = args.assets / "resources" / "spectrostream" / "encoder.safetensors"
    print(f"PyTorch {torch.__version__}, {torch.cuda.get_device_name()}", flush=True)
    started = perf_counter()
    models = load_models(None, jax_checkpoint=checkpoint, encoder_path=encoder)
    engine = A2AEngine(*models, use_graph=not args.eager)
    torch.cuda.synchronize()
    print(f"Model load: {perf_counter() - started:.2f} s", flush=True)

    musiccoca = MusicCoCa(resource_dir=args.assets / "resources" / "musiccoca")
    style = musiccoca.tokenize(musiccoca.embed(args.prompt, use_mapper=True)).tolist()
    started = perf_counter()
    engine.capture()
    torch.cuda.synchronize()
    print(f"Warm-up: {perf_counter() - started:.2f} s", flush=True)
    engine.set_controls(style=style[:6] + [-1] * (len(style) - 6), role=args.role, seed=0)

    output = np.empty_like(chunks)
    elapsed = []
    for index, chunk in enumerate(chunks):
        started = perf_counter()
        output[index] = engine.process(chunk)
        torch.cuda.synchronize()
        elapsed.append(perf_counter() - started)

    rms = float(np.sqrt(np.mean(output**2)))
    if not np.isfinite(output).all() or rms == 0:
        raise RuntimeError("MRT3 returned invalid or silent audio")
    duration = frame_count * FRAME / SAMPLE_RATE
    sf.write(args.output, output.reshape(-1, 2), SAMPLE_RATE, subtype="PCM_16")
    p50, p95, p99 = np.percentile(elapsed, [50, 95, 99]) * 1000
    print(f"Wrote {duration:.2f} s, {frame_count} frames, RMS {rms:.5f}", flush=True)
    print(f"Frame p50/p95/p99: {p50:.2f}/{p95:.2f}/{p99:.2f} ms", flush=True)
    print(f"RTF: {sum(elapsed) / duration:.3f}", flush=True)
    print(f"Peak PyTorch allocation: {torch.cuda.max_memory_allocated() / (1024**3):.2f} GiB", flush=True)


if __name__ == "__main__":
    main()
