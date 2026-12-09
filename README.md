# Wingenta

Play or hum into a microphone and hear Google Magenta RealTime 3 generate accompaniment as you go. Wingenta runs locally on Windows with NVIDIA CUDA and puts the live controls in a full-screen terminal studio.

![Wingenta Studio showing the style picker, live sliders, Mirror modes and audio status](docs/images/studio.png)

## Install on Windows

You’ll need x64 Windows, a CUDA-capable NVIDIA GPU with a current driver, Git, `uv`, and the x64 Visual C++ Redistributable. The tested GPU is an RTX 3090. Allow at least 20 GB of free disk space for the environment and model files. [Install Git](https://git-scm.com/install/windows) · [Install uv](https://docs.astral.sh/uv/getting-started/installation/) · [Microsoft runtime](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist)

Run these commands from PowerShell.

```powershell
git clone https://github.com/dustinlacewell/wingenta.git
cd wingenta
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup-windows.ps1
```

Setup creates a Python 3.12 environment with CUDA PyTorch and downloads the pinned MRT3 model and Magenta Community runtime into `%LOCALAPPDATA%\Wingenta`. This is a large first download. Subsequent sessions use the local files.

## Play

1. Open **Start Wingenta Live.cmd**. Studio starts with audio stopped.
2. Use **F2 → Audio** to pick a WASAPI input and stereo output. The Windows defaults are selected on first launch.
3. Pick one of 44 factory styles, or type a prompt such as `sparse piano chords under a hummed melody` and select **Apply**.
4. Press **F5** and play or hum. Wingenta sends the generated accompaniment to your output. Monitor your original sound through your mixer or interface.

Use **Follow input** to change how strongly the model responds to what you play. **Phrase hold** controls how long it keeps playing through a pause. **Mirror → Blend** learns the style of your input and blends it into the accompaniment as you play. **Mirror → Wait** holds playback until it has learned that style. See the [Studio guide](docs/studio.md) for live controls, MIDI, routing, and audio troubleshooting.

## Command line

```powershell
$wingenta = "$env:LOCALAPPDATA\Wingenta\.venv\Scripts\wingenta.exe"
& $wingenta devices
& $wingenta studio
& $wingenta live --prompt "sparse piano chords" --role other --cfg-audio 1.2
& $wingenta render input.wav accompaniment.wav --prompt "warm upright bass" --role bass
```

**Live** runs a microphone session in the console. **Render** accepts mono or stereo audio and writes a 48 kHz stereo WAV containing the accompaniment. Run any command with `--help` for its options.

## Development and credits

The [development guide](docs/development/README.md) covers the source layout, tests, Python API, and GPU measurements. See [third-party notices](THIRD_PARTY_NOTICES.md) for Google’s model and factory presets and the Magenta Community CUDA runtime.
