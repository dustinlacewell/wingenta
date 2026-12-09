# Windows live audio prototype

`wingenta live` opens a 48 kHz mono-input and stereo-output WASAPI stream. The inference worker duplicates mono to the model’s stereo input. The PortAudio callback copies PCM into preallocated queues and plays generated PCM from scheduled sample positions. It keeps inference, file I/O and terminal logging on the worker. The CLI uses a Python callback for this first humming prototype.

Each model frame is 1,920 samples. Input overruns leave a sample-position or epoch gap, so the worker restarts codec and model state at the next usable frame. After a stall, it skips queued input whose playback deadline is less than one inference block away and keeps the newest block for recovery. Fixed output deadlines bound accumulated delay. Missing audio fades to silence and fades back in when a generated frame arrives.

Live generation starts after two consecutive mic frames at or above `--gate-db`, after mic gain. It continues for `--hold-seconds` after the mic goes quiet, then fades out and resets model state for the next phrase. The default hold is three seconds. Audio crossing the gate during that window restarts the countdown and preserves model state. Wingenta keeps scheduling silent PCM while idle so the device clock stays continuous. The launcher opens `wingenta studio`, which starts with a sparse piano prompt and `1.2` mic guidance.

Studio initializes COM on the worker thread that opens and starts WASAPI. Its UI receives meter updates five times per second, and a separate CPU worker prepares text, reference audio and Mirror styles. The inference thread applies prepared style tokens and control changes between complete model frames. [PortAudio on WASAPI worker threads](https://github.com/PortAudio/portaudio/issues/607)

A Studio test on the RTX 3090 used VB-Audio Cable for input and Hi-Fi Cable for output. The run played a factory preview, switched factory presets mid-stream and activated Mirror with zero missed playout, drops or device flags. In a longer run that also applied a recording and a text prompt, both style changes reached the live session. That run recorded 34 drops and 1.57 seconds of missed playout.

A WASAPI loopback test with the three-second hold kept playing through a 1.7-second pause between synthetic hums and went silent after the final hold. The gate opened once and closed once, with zero missed playout, drops, or device errors. An earlier loopback test used a custom piano prompt and the `other` role.

Live console hotkeys expose mic guidance and Coherence without resetting the model. Coherence adjusts the decoder’s distance-aware weighting of its previous output. A controlled synthetic pitch-change probe held the generated history fixed and measured first-codebook probabilities at seven points after an E3-to-G3 pitch change. Input changes affected those probabilities, with modest differences across the tested mic guidance (`0.6` to `2.0`) and Coherence (`0.90` to `1.00`). The measurement covers token sensitivity to one phrase. Musical agreement still requires listening tests. [MRT3 training and history weighting](https://magenta.withgoogle.com/magenta-realtime-3) · [Hello A2A controls](https://github.com/magenta/magenta-realtime/blob/adac8156e32696298a608349cbe8e8232fcef6c1/examples/hello_a2a/ui/src/sections/GenerationSection.tsx)

The model’s eight-frame trained anticipation, two-frame codec lead cost, reported WASAPI input and output buffers, and optional signed alignment adjustment determine the fixed playout offset. The scheduler reserves at least three frames for collection and inference. For real loopback calibration, `wingenta calibrate` correlates two quiet chirps against the input and suggests an adjustment for the same device pair. Calibration PCM stays in memory. [Google MRT3 timing](https://magenta.withgoogle.com/magenta-realtime-3) · [PortAudio stream timestamps and buffering](https://python-sounddevice.readthedocs.io/en/latest/api/streams.html)

Studio’s extra playback buffer and the CLI’s `--buffer-ms` add headroom for brief stalls. The timing row reports the mean and p95 over the last 125 generated blocks. The mean needs to stay below 40 ms per block to keep up under sustained input.

Live mono capture now runs the shared SpectroStream channel stack once per block. In an RTX 3090 test with VB-CABLE input and Voicemeeter output, inference averaged 35.7 ms with Mirror off and 36.7 ms with Mirror running. Both eight-second runs had zero missed playout and zero device flags with 40 ms of extra playback buffer. The earlier control runs on the same route averaged 40.2 ms and 42.4 ms, respectively.

Live mono sessions replay the SpectroStream encoder and decoder as CUDA graphs with persistent codec state. A two-minute RTX 3090 test used Voicemeeter Out B1 into Voicemeeter AUX Input, 40 ms of extra buffer, muted output and 63 background Mirror updates. It finished with zero missed playout, capture drops, late frames, output drops or device flags. The final window averaged 31.5 ms per block with a p95 of 32.8 ms. The captured codec matched the eager codec’s PCM on the test clip, including after a reset.

## Initial audio-path verification on the RTX 3090

These runs preceded the mic gate.

| Check | Result |
| --- | --- |
| Default 48 kHz Windows device pair | AudioPro X5 microphone and AudioPro X5 headphones opened together through WASAPI |
| 60-second default-device run with headphones muted | 1,496 generated frames, 59.74 s scheduled to the output, zero missed playout, capture drops, resets, late frames, output drops or WASAPI errors |
| Inference timing in that run | p95 41.5 ms. The scheduled playout buffered those slower frames. |
| Timing on AudioPro X5 | WASAPI reports 22 ms input and 32 ms output buffers. The default playout offset is 186 ms. Physical loopback on that headset remains unmeasured. |
| Chirp calibration on the VB-Audio virtual cable | 113.7 ms measured round trip. The correction was -59.7 ms relative to the reported 54 ms. |
| 20-second input-to-output test at normal gain | Sent a synthesized hum through VB-Audio Cable into Wingenta and captured its output through VB-Audio Hi-Fi Cable. The return peak was 0.314 with zero missed playout or device errors. |

The first acoustic humming test and the ten-minute full-duplex soak remain open. The Windows standalone JUCE host and ASIO compatibility remain later work. The [M1 report](m1-inference.md) has the offline inference benchmarks and model parity checks.
