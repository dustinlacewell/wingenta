# Wingenta Studio

Open **Start Wingenta Live.cmd** after completing [installation](../README.md#install-on-windows). Press **F5** to start or stop a session, **F2** for Settings, and **Ctrl+Q** to quit. If you are using two audio devices, select both in **Settings → Audio** while stopped.

## Playing and shaping the accompaniment

Choose a factory preset with **Preview** available while stopped, or type a style prompt and select **Apply**. Choose a **Role** to focus on bass, drums, other instruments, or a combination. **Any role** lets the model choose.

Drag any slider or adjust it with the arrow keys. The pink mark on the rail shows the recommended value. Press **R** with a slider focused to return to that value. Tooltips explain the effect, range, and recommended value.

| Control | What it changes |
| --- | --- |
| Follow input | Higher values make the model rely more on the sound you’re playing. **F6/F7** adjust it. |
| Coherence | Higher values give the model’s recent accompaniment more influence over the next block. |
| Style guidance | Emphasizes the selected preset, prompt, or audio reference. |
| Role guidance | Emphasizes the selected instrument role. |
| Temperature and Top-k | Adjust sampling variation and the number of candidate tokens the model samples from. |
| Phrase hold | Keeps accompaniment running after your input falls below the gate. The default is three seconds. |
| Output level | Sets the volume of the generated accompaniment. |
| Coarse and Fine blend | Steer the overall style and finer details toward the style learned by Mirror. Negative values steer away. |

### Mirror

- **Off** uses the selected style.
- **Blend** starts when the audio gate opens and adds the learned input style once Mirror is ready.
- **Wait** starts when Mirror is ready and the audio gate is open. The first analysis needs about eight seconds of captured input.

**F8** toggles Mirror off and restores the last choice of Blend or Wait. You can adjust the blend while playing. **Settings → Mirror** contains the codebook split, token detail, and the option to apply the chosen role to Mirror.

### Presets and MIDI

Name the current setup in **Your Presets** and select **Save**. Studio also remembers your last choices across launches, including selected devices and MIDI mappings. Its settings live in `%LOCALAPPDATA%\Wingenta`.

Under **Settings → Style**, you can use a reference recording as the selected style. Wingenta analyzes up to its first ten seconds. Under **Settings → MIDI**, select a controller and a target, select **Learn**, then move the desired knob or fader.

## Audio routing

Wingenta takes a mono capture source and sends generated stereo accompaniment to the selected output. It uses the captured sound to guide the model. Use your mixer or audio interface to monitor your original performance.

For Voicemeeter Banana, send the source strip to **B1** and select **Voicemeeter Out B1** as Wingenta’s input. Send the generated audio to a separate strip, for example by selecting **Voicemeeter AUX Input** as Wingenta’s output. On that strip, enable **A1** for monitoring and turn **B1** off to keep Wingenta’s output out of its input.

| Symptom | What to check |
| --- | --- |
| Invalid device | Select the input and output again under **F2 → Audio**. Confirm each endpoint is enabled and close any app holding it in exclusive mode. `wingenta devices` lists the WASAPI choices. |
| Studio stays on Listening | Check the input meter. Use **Input gain** or lower the **Input gate** until it hears your performance. |
| Accompaniment feels like a fixed backing track | Increase **Follow input** and try lowering **Coherence**. Compare how the accompaniment changes through a change of pitch or rhythm. |
| Missed audio or drop counts increase | Check inference timing in the bottom bar against the 40 ms block budget. A larger **Extra playback buffer** can absorb short stalls at the cost of later playback. |
| Accompaniment consistently plays early or late | Use **Alignment** under **Audio**. **Calibrate loopback** sends two chirps and measures what comes back through the input. A headphone cup near the mic or a loopback cable supplies the return path. |

The bottom status bar shows inference average and p95, missed audio time, drop counts, and WASAPI error flags. Hover over each indicator for its meaning.
