# M1 native inference results

Wingenta renders native Windows accompaniment with Google’s MRT3 checkpoint on the RTX 3090. The CLI and library use the pinned Magenta Community model, retain state across frames and share the loaded weights across sessions. CUDA graphs use a separate generator for each session. The model loader reads one parameter at a time into CUDA and verifies every Depthformer parameter through PyTorch’s strict state-dict load.

The streaming encoder caches left convolution context and consumes the next input block’s first hop to complete the previous block. The old encoder evaluated a 12-frame window for each generated frame. Both paths use full FP32 encoder convolutions in the comparison below. TF32 produced three RVQ differences out of 792 when comparing the incremental and full-track shapes. With full FP32, all 792 matched and the maximum feature error was `1.18e-5`.

## RTX 3090 benchmark

Native Windows, NVIDIA driver 610.88, PyTorch 2.9.1+cu128, BF16 model with CUDA graph capture, and FP32 codec. The fixture loops the four-second M0 clip to 30 seconds at 48 kHz. Both renders use the same prompt, `warm upright bass`, bass role, seed 0 and default steering controls. Timing includes codec startup and flushing. Frame timing comes from synchronized processing of recorded input. [Google model card](https://huggingface.co/google/magenta-realtime-3/blob/d432ee581d834114ee99e1b11cca1b1d91f5b61b/README.md) · [Community engine revision](https://huggingface.co/spaces/magenta-community/magenta-rt3/tree/0996af4c382305798efb99f9a600962ef74dec51/mrt3_torch)

| Metric | Incremental encoder | Rolling-window encoder |
| --- | ---: | ---: |
| Real-time factor | 0.898 | 0.882 |
| Frame p50 / p95 / p99 | 35.42 / 38.26 / 40.05 ms | 34.85 / 37.56 / 38.41 ms |
| Encoder p50 / p95 | 5.96 / 8.20 ms | 5.31 / 7.82 ms |
| Model p50 / p95 | 24.78 / 26.36 ms | 24.87 / 25.49 ms |
| Decoder p50 / p95 | 4.11 / 4.52 ms | 4.12 / 4.59 ms |
| Model load / session warm-up | 6.25 s / 0.89 s | 6.52 s / 1.16 s |
| First PCM from warmed file session | 77.1 ms | 97.8 ms |
| PyTorch allocated / reserved / peak allocated | 4,705 / 4,954 / 4,779 MiB | 4,701 / 4,952 / 4,774 MiB |

The benchmark produced a local 30-second accompaniment at 48 kHz stereo PCM16 with 1,440,000 samples per channel. SHA-256 `ed4623b3d9373614a09926b9d26af15be7d12a01eada49d2cc902ae81b1d1e82`. Both paths ran faster than playback. The rolling window was slightly faster in this run. Wingenta defaults to incremental encoding because it matches full-track tokens and preserves the encoder’s causal receptive field across windows. The 40.05 ms p99 shows the margin is already narrow at occasional frames before device I/O. See the [live audio report](live-audio.md) for device tests and playout measurements.

## Correctness checks

- The CUDA session regression rendered identical PCM across full and irregular chunks, including cache rollover and a partial final frame. It used independent sessions with the same seed, a bass-to-drums role change at a frame boundary and an explicit reset. Removing the role change preserved the prefix and changed the suffix.
- The eager CLI rendered a 44.1 kHz mono fixture with a masked role to 48 kHz stereo, including its partial last frame.
- Google’s `generate_test_reference_a2a.py` produced three FP32 reference steps in Ubuntu WSL2 using the official raw weights. In native Windows CUDA, the FP32 model reproduced all teacher-forced tokens, with worst temporal error `9.16e-5` and worst capped depth-logit error `6.68e-5`, below the `1e-3` reference tolerance. This covered all twelve codebooks over three steps. The BF16 renderer used for the benchmark is a separate run. [Google reference generator](https://github.com/magenta/magenta-realtime/blob/adac8156e32696298a608349cbe8e8232fcef6c1/scripts/generate_test_reference_a2a.py) · [Google parity tolerances](https://github.com/magenta/magenta-realtime/blob/adac8156e32696298a608349cbe8e8232fcef6c1/tests/test_bitlevel_parity_a2a.py)

## Reproduce

Create a four-second `input.wav` using `demo1.m4a` and the [reference setup](project-spec.md#bring-up-the-reference). Run the following from the Wingenta repository root.

```powershell
$wingenta = Join-Path $env:LOCALAPPDATA 'Wingenta'
$wingPython = "$wingenta\.venv\Scripts\python.exe"
$env:WINGENTA_ASSETS = "$wingenta\assets\magenta-rt-v3"
$env:WINGENTA_COMMUNITY = "$wingenta\community"
$env:WINGENTA_TEST_AUDIO = (Resolve-Path input.wav).Path
& $wingPython -m unittest discover -s tests -v
& $wingPython tools/probes/check_mrt3_parity.py `
  $env:WINGENTA_ASSETS $env:WINGENTA_COMMUNITY "$wingenta\reference\mrt3_base"
ffmpeg -stream_loop -1 -i input.wav -t 30 -c:a pcm_s16le input-30s.wav
& "$wingenta\.venv\Scripts\wingenta.exe" render input-30s.wav accompaniment.wav `
  --prompt "warm upright bass" --role bass --profile
```

Use `--window-encoder` to profile the rolling-window baseline and `--eager` to debug execution without CUDA graph capture. The `reference` directory on this machine contains the generated JAX fixtures. For regeneration, run Google’s script from the pinned upstream checkout with `MAGENTA_HOME` set to the parent of its `magenta-rt-v3` asset directory. Use the script’s default checkpoint name so the current path resolver returns a `Path` and place the WSL checkpoint on the Linux filesystem for the reference run.
