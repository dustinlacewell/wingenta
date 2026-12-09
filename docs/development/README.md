# Development

## Source layout

| Path | Purpose |
| --- | --- |
| [`wingenta/`](../../wingenta/) | CLI, Textual Studio, WASAPI stream, and CUDA inference |
| [`scripts/`](../../scripts/) | Windows setup |
| [`tests/`](../../tests/) | Live scheduling, UI, and GPU regression tests |
| [`tools/probes/`](../../tools/probes/) | Upstream probes and parity checks |
| [`docs/development/`](./) | Design and performance notes |

Setup installs Wingenta in editable mode. Use the environment’s Python from the repository root to run the tests.

```powershell
$wingData = Join-Path $env:LOCALAPPDATA 'Wingenta'
$wingPython = Join-Path $wingData '.venv\Scripts\python.exe'
& $wingPython -m unittest discover -s tests -v
```

The live scheduling and Studio tests use simulated audio or devices. Use `-SkipAssets` with the setup script if you only need these tests. For the optional CUDA tests, set the following paths before running the suite. The fixture is a 48 kHz stereo WAV with at least 64 complete 40 ms blocks.

```powershell
$env:WINGENTA_ASSETS = Join-Path $wingData 'assets\magenta-rt-v3'
$env:WINGENTA_COMMUNITY = Join-Path $wingData 'community'
$env:WINGENTA_TEST_AUDIO = (Resolve-Path .\input.wav).Path
& $wingPython -m unittest discover -s tests -v
```

See [the reference setup](project-spec.md#bring-up-the-reference) for the benchmark fixture. You can also pass `--assets` and `--community` to the CLI to use an existing download.

## Python inference API

`InferenceWorker` loads the model once. Call `prepare_controls()` to compute style tokens and `start_session()` to create an independent stream. A session accepts arbitrary-length stereo chunks at 48 kHz. `set_controls()` applies prepared settings to the next complete frame, and `reset()` starts a new stream with the same controls and seed unless a new seed is supplied.

Concatenate the output of each `process()` call with `finish()`. The raw stream includes two startup codec frames. Drop the first 3,840 samples per channel to match the file renderer.

## Engineering notes

- [Windows audio scheduling, calibration, and measurements](live-audio.md)
- [GPU benchmarks, encoder comparisons, and parity](m1-inference.md)
- [Original project specification and reference setup](project-spec.md)
- [Upstream model and runtime analysis](upstream-analysis.md)
