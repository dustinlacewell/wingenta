# Wingenta project specification

Build a standalone Windows 11 application that listens to a musician and plays synchronized stereo accompaniment using Google’s MRT3 weights on the local RTX 3090. The first release takes a mic or instrument input. Ableton Live gets a VST3 after the standalone audio path passes its live tests. Develop in one Wingenta workspace with separate inference and native host boundaries so that benchmarks, the standalone and the plugin can share a protocol.

See the [upstream analysis](upstream-analysis.md) for pinned revisions, dependency and checkpoint inventories, reference behavior, probe results and conversion details.

## Bring up the reference

Keep the upstream checkout and weights outside the Wingenta source directory. On Windows, start with Git, `uv`, 64-bit Python 3.12, an NVIDIA driver and the Visual C++ runtime. `ffmpeg` is useful for preparing a 48 kHz stereo fixture. Allow at least 20 GB for the raw checkpoint, resource files and Python environment. Set `MAGENTA_HOME` to the **parent** of the versioned asset directory for the upstream CLI.

```powershell
$wingM0 = Join-Path $env:LOCALAPPDATA 'Wingenta\mrt3-reference'
git clone --branch v3.0.0 --depth 1 https://github.com/magenta/magenta-realtime.git "$wingM0\upstream"
uv venv --python 3.12 "$wingM0\.venv"
$wingPython = "$wingM0\.venv\Scripts\python.exe"
uv pip install --python $wingPython "$wingM0\upstream"
$env:MAGENTA_HOME = "$wingM0\assets"
$wingMrt = "$wingM0\.venv\Scripts\mrt.exe"
& $wingMrt models init --a2a
& $wingMrt checkpoints download mrt3_base --a2a
```

Use the Magenta Community engine as the native CUDA starting point. Pin its checkout as a reference dependency and invoke the engine directly. Both the hosted web UI and ZeroGPU are outside this local run. The tested torch build uses CUDA 12.8. [Magenta Community engine](https://huggingface.co/spaces/magenta-community/magenta-rt3/blob/0996af4c382305798efb99f9a600962ef74dec51/mrt3_torch/engine.py) · [PyTorch installer](https://pytorch.org/get-started/locally/)

```powershell
git clone https://huggingface.co/spaces/magenta-community/magenta-rt3 "$wingM0\community"
git -C "$wingM0\community" checkout --detach 0996af4c382305798efb99f9a600962ef74dec51
uv pip install --python $wingPython --index-url https://download.pytorch.org/whl/cu128 'torch==2.9.1+cu128'
ffmpeg -i "$wingM0\upstream\examples\hello_a2a\demo\demo1.m4a" -t 4 -ac 2 -ar 48000 input.wav
& $wingPython -u tools/probes/probe_mrt3_torch.py input.wav accompaniment.wav `
  --assets "$env:MAGENTA_HOME\magenta-rt-v3" --community "$wingM0\community"
```

### MLX and JAX references

Google’s exported MLX graph and raw JAX implementation are independent references. `mrt models download mrt3_base --a2a` fetches the export separately. Native Windows MLX 0.32.1 experimentation additionally needs the backend wheel and its single-GPU Windows dependencies. The probe adds wheel DLL directories at startup. The machine’s CUDA toolkit can supply headers for operators compiled at runtime. See the upstream analysis for the observed loader failures.

```powershell
uv pip install --python $wingPython "$wingM0\upstream[mlx]"
uv pip install --python $wingPython --no-deps `
  'mlx-cuda-12==0.32.1' 'nvidia-cublas-cu12==12.9.2.10' `
  'nvidia-cufft-cu12==11.4.1.4' 'nvidia-cuda-nvrtc-cu12==12.9.86' `
  'nvidia-cudnn-cu12==9.10.2.21'
& $wingPython -u tools/probes/probe_mrt3.py input.wav accompaniment.wav `
  --assets "$env:MAGENTA_HOME\magenta-rt-v3"
```

For a GPU experiment under Ubuntu WSL2, validate `nvidia-smi` in the distro and keep the environment in its Linux filesystem. The following assumes `uv` is installed in WSL and uses the Windows-mounted asset directory, including the separate export download. `uv venv` can create the environment without distro `ensurepip`. Run one GPU benchmark at a time when recording timing.

```bash
wing_ref="$HOME/wingenta-mrt3-reference"
git clone --branch v3.0.0 --depth 1 https://github.com/magenta/magenta-realtime.git "$wing_ref/upstream"
uv venv --python 3.12 "$wing_ref/.venv"
wing_python="$wing_ref/.venv/bin/python"
uv pip install --python "$wing_python" 'mlx[cuda12]==0.32.1' "$wing_ref/upstream[mlx]"
"$wing_python" -u tools/probes/probe_mrt3.py input.wav accompaniment.wav \
  --assets /mnt/c/path/to/assets/magenta-rt-v3
```

For an Apple Silicon reference, use the same upstream source and asset commands with the `[mlx]` extra and its macOS MLX default. For raw-weight parity, install upstream `[jax]` and a supported GPU JAX build for the platform before generating its forced-token fixtures. [JAX installation](https://docs.jax.dev/en/latest/installation.html) · [Upstream A2A guide](https://github.com/magenta/magenta-realtime/blob/adac8156e32696298a608349cbe8e8232fcef6c1/docs/audio_to_audio.md)

## M0 — Reference and backend decision

Record a deterministic fixture, its SHA-256, runtime and model revisions, GPU/driver, control settings and PCM output. The probe feeds 40 ms waveform chunks through the community engine with persistent state, validates the finite/nonzero signal, and reports elapsed time, percentiles and allocator memory. Spot-check the recording for audible accompaniment. For a stronger parity fixture, capture input RVQ tokens, a forced output frame and depth logits, native-format PCM, and both encoder and model state across a boundary. Compare against the Apple reference and raw JAX reference where available. Save process exit status alongside metrics.

Decision order for this machine:

1. Validate the community PyTorch CUDA path with the official raw checkpoint and streaming WAV fixture. Confirm native process exit, frame shape, timings and audio. Use eager mode as a debugging control and benchmark graph capture as the streaming candidate.
2. Obtain a second reference from upstream MLX on Apple Silicon or the JAX forced-token tool. Use it to check token alignment, long-context rollover, style/role guidance and output delay. Keep the WSL2 MLX path as a compatibility probe.
3. Adopt the community components that pass parity and improve only the measured bottleneck. In particular, the current encoder reruns an overlapping window per live frame. Measure the cost before replacing it with a stateful convolution implementation.

## M1 — Native file-to-file inference

See the [M1 benchmark and parity results](m1-inference.md) for the implementation and measured acceptance checks.

- Expose a headless command such as `wingenta render in.wav out.wav --prompt "warm upright bass" --role bass`. Log actual backend/device and model revision. Resample once on input to 48 kHz stereo. Define whether the encoder is flushed and whether renderer output is time-aligned or raw. Assert the documented output length. Include all seven upstream role combinations plus masked role.
- Create a persistent inference session. Load immutable weights once per worker, initialize independent encoder and model state per session, and allow style, role, temperature, top-k and three guidance controls to update at frame boundaries. Tokenize style on a control thread and cache by prompt/settings. Reset on a new session or an explicit stream discontinuity.
- Pass real-weight loading, full PCM input/output, forced-token parity within measured tolerances, and chunk equivalence with identical controls and state. Use spans that cross a partial frame, startup/flush, cache rollover and a role change. Report model load time, first-output latency, peak/resident memory, stage timings and total real-time factor (RTF = elapsed generation time divided by output audio duration).

## M2 — Live Windows audio

- JUCE C++ host owns device input/output and clock. Bring up WASAPI first, then ASIO for supported interfaces. Capture at the hardware block size, resample outside the callback when needed, and carry 48 kHz stereo frames to the worker. Use bounded single-producer/single-consumer rings. The callback uses preallocated buffers and performs no inference, allocation, waiting or synchronous IPC.
- The worker owns weights, context and model state. Carry sequence index, session identity and discontinuity status with each frame. Use shared-memory PCM and a local control channel when crossing a process boundary. On underrun render silence with a short ramp. On overrun discard stale frames according to a documented policy and reset state when history has a gap. Reconnection should recover with a fresh session and bounded playout queues.
- Measure physical input/output delay and apply a host offset using the eight-frame trained lead and the measured pipeline. Track queue depth, under/overruns and observed drift. Test with an interface, reconfiguration, unplug/reconnect and switching between supported sample rates. Treat system loopback capture as a device feature separate from the model’s own output feedback mode.
- Pass a ten-minute full-duplex run with sustained ≥25 output frames/s, RTF <1, stable memory, bounded queue latency and zero inference-related dropouts under the declared test conditions. Measure p50, p95 and p99 processing times and physical round trip separately. Repeat for one hour before release. A single short file run is a preliminary measurement.

## M3 — Standalone release

Ship a local Windows application with device selection, model-loading status, input and output meters, start/stop, input gain, text prompt, roles, temperature/top-k and guidance controls, calibration, presets, and a diagnostic view of frame timings, queue depth, underruns, GPU utilization and VRAM. Keep inference warm while idle. Provide a first-run model download with pinned revisions, progress, hash verification and restartable partial downloads. Support normal live use after downloading the assets once.

## M4 — Ableton Live VST3

Use the same audio host contract and persistent worker. Take Ableton track input and return generated stereo audio. Define transport/discontinuity behavior for start, stop, seek, loop and sample-rate or buffer-size changes. Expose automatable musical controls and serialize presets with stable parameter IDs. Give each instance independent session state. Measure credible concurrent-instance capacity before promising simultaneous real-time sessions. Verify plugin scanning, routing, automation, transport and project reload in Ableton Live on the target host.
