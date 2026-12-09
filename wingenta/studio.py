"""The full-screen Wingenta terminal instrument."""

from dataclasses import asdict, dataclass, replace
from importlib.resources import files
import json
from math import gcd, log10
from pathlib import Path
from threading import Event

from rich.text import Text
from scipy.signal import resample_poly
import soundfile as sf
from textual import on
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Grid, Horizontal, Vertical, VerticalScroll
from textual.message import Message
from textual.theme import Theme
from textual.widgets import (Button, ContentSwitcher, Footer, Input, Label, ProgressBar, RadioButton, RadioSet,
                             Select, Static, Switch, TabbedContent, TabPane)

from ._slider import Slider
from .calibration import measure_loopback
from .inference import ROLE_NAMES, SAMPLE_RATE, Controls, InferenceWorker
from .live import AudioDeviceError, LiveMix, audio_device_errors, open_live_stream, resolve_live_devices, wasapi_options, wasapi_thread
from .studio_engine import (MIRROR_PREROLL, MirrorMode, StudioPreferences, StudioSession, StudioSettings,
                            factory_presets, read_preferences, read_user_presets, write_json, write_user_presets)


@dataclass(frozen=True)
class Field:
    key: str
    title: str
    low: float
    high: float
    group: str = "controls"
    integer: bool = False
    recommended: float | None = None
    step: float | None = None
    unit: str = ""
    scale: int = 1
    special: dict | None = None
    logarithmic: bool = False

    def read(self, settings):
        target = getattr(settings, self.group) if self.group else settings
        return getattr(target, self.key)

    def update(self, settings, value):
        upper = max(self.high, self.read(settings)) if self.key == "hold_seconds" else self.high
        if not self.low <= value <= upper:
            raise ValueError(f"{self.title} must be between {self.low:g} and {self.high:g}")
        if not self.group:
            return replace(settings, **{self.key: value})
        return replace(settings, **{self.group: replace(getattr(settings, self.group), **{self.key: value})})


HOLD = Field("hold_seconds", "Phrase hold", 0, 30, "mix", recommended=3, step=0.5, unit=" s")
LIVE_CONTROLS = (
    Field("cfg_audio", "Follow input", 0, 2, recommended=1.2, step=0.1),
    Field("coherence", "Coherence", 0, 1, recommended=0.95),
    Field("cfg_style", "Style guidance", -1, 4, recommended=1.4, step=0.1),
    Field("cfg_role", "Role guidance", -1, 4, recommended=3.6, step=0.1),
    Field("temperature", "Sampling temperature", 0, 3, recommended=1.0, special={0: "Fixed"}),
    Field("top_k", "Candidate pool (top-k)", 1, 1024, integer=True, recommended=30, logarithmic=True),
    HOLD, Field("gain", "Output level", 0, 1, "mix", recommended=0.5, unit="%", scale=100),
)
STYLE_TUNING = (
    Field("style_resolution", "Style detail", 0, 12, integer=True, recommended=6),
    Field("variant", "Variant", 0, 1023, "", True, 0), Field("sub_variant", "Sub-variant", 0, 1023, "", True, 0),
    Field("detail_variant", "Detail variant", 0, 1023, "", True, 0),
)
BLEND_LABELS = {-1: "Away", 0: "Base", 1: "Mirror"}
MIRROR_BLEND = (
    Field("coarse_style", "Coarse blend", -1, 1, recommended=0.25, unit="%", scale=100, special=BLEND_LABELS),
    Field("fine_style", "Fine blend", -1, 1, recommended=0.15, unit="%", scale=100, special=BLEND_LABELS),
)
MIRROR_TUNING = (
    Field("cutoff", "Coarse/fine split", 0, 12, recommended=3, step=1),
    Field("mirror_resolution", "Mirror detail", 0, 12, integer=True, recommended=6),
)
AUDIO = (
    Field("mic_gain_db", "Input gain", -24, 30, "mix", recommended=0, step=1, unit=" dB"),
    Field("gate_db", "Input gate", -120, 0, "mix", recommended=-48, step=1, unit=" dBFS", special={-120: "Always on"}),
    Field("alignment_ms", "Alignment", -150, 150, "mix", recommended=0, step=1, unit=" ms"),
    Field("buffer_ms", "Extra playback buffer", 0, 160, "mix", recommended=40, step=10, unit=" ms"),
)
FIELDS = {field.key: field for field in (*LIVE_CONTROLS, *STYLE_TUNING, *MIRROR_BLEND, *MIRROR_TUNING, *AUDIO)}
MIDI_FIELDS = (*LIVE_CONTROLS, *MIRROR_BLEND, *AUDIO[:2])
RESOLUTION_FIELDS = {"style_resolution", "mirror_resolution"}
RESOLUTION_NAMES = {0: "Off", 4: "Broad", 6: "Balanced · recommended", 8: "Detailed", 12: "Full"}
TECHNICAL_TABS = {"audio", "generation", "mirror-tab", "midi"}
FIELD_HELP = {
    "cfg_audio": "Controls how strongly the model follows the captured phrase. Raise it for a closer response to what you play. F6/F7",
    "coherence": "Weights the model’s recent accompaniment. Lower it to give new phrases more room to change the groove.",
    "gain": "Sets the volume of the generated accompaniment at the selected output.",
    "hold_seconds": "Keeps accompaniment going for this long after the input falls below the gate, so you can breathe between notes. Takes effect while playing.",
    "cfg_style": "Weights the selected preset, text prompt or reference audio. Raise it to emphasize that sound.",
    "cfg_role": "Weights the selected instrument role. Raise it to make the accompaniment stick more closely to that part.",
    "temperature": "Controls how much variation sampling introduces. Fixed mode always picks the most likely token.",
    "top_k": "Limits sampling to this many of the most likely tokens. A smaller pool tends to give more predictable results.",
    "style_resolution": "Sets how many tokens describe the selected style. Broad keeps the overall character. Full keeps all 12 tokens.",
    "variant": "Shifts the selected style from its second token onward. Zero uses the original tokens.",
    "sub_variant": "Shifts the style from its third token onward for finer changes. Zero leaves this part alone.",
    "detail_variant": "Shifts the style from its fourth token onward. Zero leaves the fine detail alone.",
    "coarse_style": "In Blend or Wait, steer the overall accompaniment style toward the live input. Negative values steer away.",
    "fine_style": "In Blend or Wait, steer the finer details of the accompaniment style toward the live input. Negative values steer away.",
    "cutoff": "Sets the boundary between the coarse and fine codebooks for Mirror’s blend weights.",
    "mirror_resolution": "Sets how many tokens describe the style Mirror learns from live audio. Off masks that style.",
    "mic_gain_db": "Boosts or cuts captured audio before it reaches the gate and the model.",
    "gate_db": "Sets how loud the input must be before accompaniment starts. Always on keeps generation active during silence.",
    "alignment_ms": "Shifts accompaniment timing relative to the captured sound. Positive values play it later.",
    "buffer_ms": "Gives playback more time to absorb brief inference stalls. A larger buffer adds playback latency.",
}
MIRROR_OPTIONS = (
    (MirrorMode.OFF, "Off", "Use the selected style without analyzing the live input for style."),
    (MirrorMode.LIVE, "Blend", "Play when the input gate opens and blend in the live style once Mirror has learned it."),
    (MirrorMode.WAIT, "Wait", "Keep the accompaniment silent until Mirror has learned a usable style from the input."),
)


class StudioEvent(Message):
    def __init__(self, kind, value=None):
        super().__init__()
        self.kind = kind
        self.value = value


class StudioApp(App):
    TITLE = "Wingenta"
    BINDINGS = [
        Binding("f5", "transport", "Start / stop", priority=True),
        Binding("f2", "settings", "Settings", priority=True),
        Binding("escape", "dashboard", show=False),
        Binding("f6", "mic_guidance(-0.1)", "Follow −", show=False, priority=True),
        Binding("f7", "mic_guidance(0.1)", "Follow +", show=False, priority=True),
        Binding("f8", "mirror", "Mirror", priority=True),
        Binding("ctrl+q", "quit", "Quit", priority=True),
    ]
    CSS_PATH = Path(__file__).with_name("studio.tcss")

    def __init__(self, args, data_dir):
        super().__init__()
        self.register_theme(Theme(name="wingenta", primary="#62ecff", secondary="#ff71ca", accent="#ae80ff",
                                  foreground="#edeaff", background="#090916", surface="#16132b",
                                  panel="#21183e", success="#46dfcc", error="#ff618e", warning="#ffd389"))
        self.theme = "wingenta"
        self.args = args
        self.data_dir = data_dir
        self.factory = factory_presets()
        default_controls = Controls(prompt="soft sparse piano chords under a hummed melody", role="other",
                                    cfg_audio=1.2, coherence=0.95, coarse_style=0.25, fine_style=0.15)
        defaults = StudioPreferences(StudioSettings(default_controls, LiveMix(buffer_ms=40)))
        self.preferences_file = data_dir / "studio-state.json"
        self.preference_error = None
        try:
            self.preferences = read_preferences(self.preferences_file, defaults)
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
            self.preferences = defaults
            self.preference_error = f"Could not restore Studio settings · {error}"
        if self.preferences.settings_tab not in TECHNICAL_TABS:
            self.preferences = replace(self.preferences, settings_tab="audio")
        if self.preferences.midi_target not in {field.key for field in MIDI_FIELDS}:
            self.preferences = replace(self.preferences, midi_target="cfg_audio")
        if self.preferences.last_mirror_mode not in (MirrorMode.LIVE, MirrorMode.WAIT):
            self.preferences = replace(self.preferences, last_mirror_mode=MirrorMode.LIVE)
        self.settings = self.preferences.settings
        if self.settings.preset and self.settings.preset not in self.factory:
            self.settings = replace(self.settings, preset="")
        overrides = {name: getattr(args, name) for name in
                     ("prompt", "role", "temperature", "top_k", "cfg_style", "cfg_audio", "cfg_role", "coherence")
                     if getattr(args, name, None) is not None}
        if overrides.get("role") == "masked":
            overrides["role"] = None
        if "prompt" in overrides:
            self.settings = replace(self.settings, preset="", reference="")
            self.preferences = replace(self.preferences, prompt_draft=None, reference_draft=None)
        self.settings = replace(self.settings, controls=replace(self.settings.controls, **overrides))
        self.device_names = {}
        self.midi_ports = []
        self._preferences_timer = None
        self._preferences_dirty = False
        self.user = {}
        self.user_file = data_dir / "studio-presets.json"
        self.user_load_error = None
        self.midi_file = data_dir / "studio-midi.json"
        self.midi_bindings = {}
        self.midi_in = None
        self.midi_learn = None
        self.worker_model = None
        self.stopping = Event()
        self.phase = "idle"

    def _control(self, field, *, compact=False):
        value = field.read(self.settings)
        if field.key in RESOLUTION_FIELDS:
            options = [(f"{RESOLUTION_NAMES[count]} ({count} tokens)" if count in RESOLUTION_NAMES else f"{count} tokens", count)
                       for count in range(13)]
            return Vertical(Label(field.title), Select(options, value=value, allow_blank=False, id=field.key,
                                                      tooltip=FIELD_HELP[field.key]),
                            classes="choice-control")
        maximum = max(field.high, value) if field is HOLD else field.high
        title = {"temperature": "Temperature", "top_k": "Top-k"}.get(field.key, field.title) if compact else field.title
        return Slider(title, value, field.low, maximum, integer=field.integer, id=field.key,
                      recommended=field.recommended, step=field.step, unit=field.unit, scale=field.scale,
                      special=field.special, logarithmic=field.logarithmic, description=FIELD_HELP[field.key],
                      compact=compact,
                      short_title={"cfg_audio": "Follow", "cfg_style": "Style guide", "cfg_role": "Role guide",
                                   "gain": "Volume"}.get(field.key))

    @staticmethod
    def _indicator(content, description, *, id=None, classes=None):
        indicator = Static(content, markup=False, id=id, classes=classes)
        indicator.tooltip = description
        return indicator

    def compose(self) -> ComposeResult:
        with Horizontal(id="deck"):
            yield Label("[#ff75c9]▰[/][#65eaff]▰  W I N G E N T A[/]", id="brand")
            yield Label("[#65eaff]Wingenta[/]", id="brand-short")
            yield Static("Ready", id="status", markup=False)
            yield Button("Settings", id="settings-toggle", tooltip="Open or close audio, model, Mirror and MIDI settings. F2")
            yield Button("▶ Start", id="transport", variant="success", tooltip="Start or stop live capture and accompaniment. F5")
        with Horizontal(id="meters"):
            yield self._indicator("↘", "Captured input peak after input gain.", classes="mark")
            yield ProgressBar(total=60, show_percentage=False, show_eta=False, id="mic-meter")
            yield self._indicator("−∞ dBFS", "Captured input peak after input gain.", id="mic-db", classes="meter-value")
            yield self._indicator("↗", "Generated accompaniment peak after output level.", classes="mark")
            yield ProgressBar(total=60, show_percentage=False, show_eta=False, id="output-meter")
            yield self._indicator("−∞ dBFS", "Generated accompaniment peak after output level.",
                                  id="output-db", classes="meter-value")
        with ContentSwitcher(initial="dashboard", id="workspace"):
            with VerticalScroll(id="dashboard"):
                with Horizontal(classes="split"):
                    with Vertical(classes="card -voice") as voice:
                        voice.border_title = "STYLE"
                        with Horizontal(classes="row"):
                            yield Select([("Custom style", ""), *[(p.title, i) for i, p in self.factory.items()]],
                                         value=self.settings.preset, allow_blank=False, id="factory",
                                         tooltip="Load factory style tokens and their suggested accompaniment role.")
                            yield Button("Preview", id="preview", tooltip="Play the selected factory preset’s example clip while stopped.")
                        with Horizontal(classes="row"):
                            prompt = self.preferences.prompt_draft
                            yield Input(self.settings.controls.prompt if prompt is None else prompt,
                                        placeholder="Describe the accompaniment", id="prompt",
                                        tooltip="Describe the sound, instruments or feel you want the model to play. Enter applies the draft.")
                            yield Button("Apply", id="apply-prompt", tooltip="Use the text prompt as the accompaniment style.")
                        with Horizontal(classes="row"):
                            yield self._indicator("♫", "Which instruments the model should accompany you with.", classes="mark")
                            yield Select([("Any role", "masked"), *[(r.replace("+", " + ").title(), r) for r in ROLE_NAMES]],
                                         value=self.settings.controls.role or "masked", allow_blank=False, id="role",
                                         tooltip="Choose bass, drums, other instruments or a combination. Any role lets the model choose.")
                        yield Static("", id="style", markup=False, classes="status-line")
                    with Vertical(classes="card -perform") as performance:
                        performance.border_title = "LIVE CONTROLS"
                        yield Grid(*(self._control(field, compact=True) for field in LIVE_CONTROLS),
                                   classes="numbers live-grid")
                with Horizontal(classes="card split -mirror"):
                    with Vertical(id="mirror-controls"):
                        with Horizontal(id="mirror-row"):
                            yield self._indicator("Mirror", "Mirror learns style from the recent input.", id="mirror-label")
                            yield RadioSet(*(RadioButton(label, self.settings.mirror_mode == mode, id=f"mirror-{mode}",
                                                         tooltip=description, compact=True)
                                             for mode, label, description in MIRROR_OPTIONS),
                                           id="mirror-mode", compact=True, tooltip="Choose how Mirror uses the recent input’s style.")
                        with Horizontal(id="mirror-line"):
                            yield Static("", id="mirror-status", markup=False)
                            yield ProgressBar(total=MIRROR_PREROLL, show_percentage=False, show_eta=False,
                                              id="mirror-progress")
                    yield Grid(*(self._control(field, compact=True) for field in MIRROR_BLEND),
                               classes="numbers live-grid", id="mirror-blend")
                with Vertical(classes="card -session") as presets:
                    presets.border_title = "YOUR PRESETS"
                    with Horizontal(classes="row preset-row"):
                        yield Select([], prompt="Load a preset", id="user-presets", compact=True,
                                     tooltip="Restore a saved style and its performance and model settings.")
                        yield Input(self.preferences.preset_name, placeholder="Preset name", id="preset-name", compact=True,
                                    tooltip="Name the current style and performance settings before saving.")
                        yield Button("Save", id="save-preset", compact=True,
                                     tooltip="Save the current settings under this preset name.")
            with TabbedContent(initial=self.preferences.settings_tab, id="technical"):
                with TabPane("Audio", id="audio"):
                    with VerticalScroll():
                        with Vertical(classes="card -technical") as devices:
                            devices.border_title = "DEVICES"
                            with Horizontal(classes="row"):
                                yield Label("Input", classes="row-label")
                                yield Select([("Windows default", "")], value="", allow_blank=False, id="mic-device",
                                             tooltip="Choose which WASAPI source Wingenta listens to. Change devices while stopped.")
                            with Horizontal(classes="row"):
                                yield Label("Output", classes="row-label")
                                yield Select([("Windows default", "")], value="", allow_blank=False, id="out-device",
                                             tooltip="Choose where the generated accompaniment plays. Change devices while stopped.")
                        with Vertical(classes="card -technical") as audio:
                            audio.border_title = "AUDIO"
                            yield Grid(*(self._control(field) for field in AUDIO), classes="numbers")
                            yield Button("Calibrate loopback", id="calibrate",
                                         tooltip="Play two chirps and use their measured round trip to set Alignment. Bring a headphone cup near the mic or connect a loopback.")
                with TabPane("Style", id="generation"):
                    with VerticalScroll():
                        with Vertical(classes="card -technical") as model:
                            model.border_title = "STYLE TOKENS"
                            yield Grid(*(self._control(field) for field in STYLE_TUNING), classes="numbers")
                        with Vertical(classes="card -technical") as reference:
                            reference.border_title = "AUDIO STYLE REFERENCE"
                            with Horizontal(classes="row"):
                                draft = self.preferences.reference_draft
                                yield Input(self.settings.reference if draft is None else draft,
                                            placeholder="Path to WAV, FLAC or MP3", id="reference",
                                            tooltip="Wingenta reads up to the first ten seconds of this file for its style.")
                                yield Button("Apply", id="apply-reference", tooltip="Use this recording as the accompaniment style.")
                with TabPane("Mirror", id="mirror-tab"):
                    with VerticalScroll():
                        with Vertical(classes="card -technical") as mirror:
                            mirror.border_title = "MIRROR TUNING"
                            yield Grid(*(self._control(field) for field in MIRROR_TUNING), classes="numbers")
                            with Horizontal(classes="row"):
                                yield Label("Keep accompaniment role", classes="toggle-label")
                                yield Switch(self.settings.controls.mirror_obeys_role, id="mirror-role",
                                             tooltip="Apply the selected instrument role to the Mirror branch as well as the base style.")
                with TabPane("MIDI", id="midi"):
                    with VerticalScroll():
                        with Vertical(classes="card -technical") as midi:
                            midi.border_title = "MIDI INPUT"
                            with Horizontal(classes="row"):
                                yield Select([("Disconnected", -1)], value=-1, allow_blank=False, id="midi-port",
                                             tooltip="Choose the MIDI controller that sends knobs and faders to Wingenta.")
                                yield Button("Refresh", id="midi-refresh", tooltip="Rescan available MIDI controllers.")
                            with Horizontal(classes="row"):
                                yield Select([(f.title, f.key) for f in MIDI_FIELDS], value=self.preferences.midi_target,
                                             allow_blank=False, id="midi-target",
                                             tooltip="Choose the Wingenta control you want to map or clear.")
                                yield Button("Learn", id="midi-learn", tooltip="Map the next MIDI knob or fader you move to this control.")
                                yield Button("Clear", id="midi-clear", tooltip="Remove MIDI mappings for the selected control.")
                            yield Static("", id="midi-mappings", markup=False)
        yield Static("", id="feedback", markup=False)
        with Horizontal(id="telemetry"):
            yield self._indicator("◷ — ms", "Inference time per block, average / 95th percentile. The block budget is 40 ms.",
                                  id="inference-stat")
            yield self._indicator("⊘ 0 ms", "Total audio time missed at playback deadlines during this run.", id="missed-stat")
            yield self._indicator("↓0 ↷0 ↑0", "Counts for this run: capture drops / late frames / output drops.", id="drops-stat")
            yield self._indicator("⚑0", "Input and output errors reported by the audio driver during this run.", id="flags-stat")
        yield Footer()

    def on_mount(self):
        if self.preference_error:
            self._feedback(self.preference_error)
        for direction, channels, selector, override, remembered in (
            ("input", 1, "mic-device", self.args.input_device, self.preferences.input_device),
            ("output", 2, "out-device", self.args.output_device, self.preferences.output_device),
        ):
            try:
                options = wasapi_options(direction, channels)
                self.device_names[selector] = names = {number: label.rsplit(" [", 1)[0] for label, number in options}
                options = [(name.split(" (VB-Audio ", 1)[0], number) for number, name in names.items()]
                selection = override or remembered
                selected = ""
                if selection:
                    matches = [number for number, name in names.items() if selection.casefold() == name.casefold()]
                    if override and not matches:
                        matches = [number for number, name in names.items()
                                   if number == override or (not override.isdecimal() and override.casefold() in name.casefold())]
                    if len(matches) == 1:
                        selected = matches[0]
                    else:
                        selected = "unavailable"
                        options = [*options, (f"Unavailable · {selection}", selected)]
                        self.device_names[selector][selected] = selection
                select = self.query_one(f"#{selector}", Select)
                with select.prevent(Select.Changed):
                    select.set_options([("Windows default", ""), *options])
                    select.value = selected
            except Exception as error:
                self._feedback(str(error))
        try:
            self.user = read_user_presets(self.user_file)
            self._user_options()
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
            self.user_load_error = error
            self._feedback(f"Cannot read your presets · {error}")
        try:
            if self.midi_file.exists():
                raw = json.loads(self.midi_file.read_text(encoding="utf-8"))
                valid = {field.key for field in MIDI_FIELDS}
                for address, key in raw.items():
                    channel, _, cc = address.partition(":")
                    if (isinstance(key, str) and key in valid and channel.isdecimal() and cc.isdecimal()
                            and 1 <= int(channel) <= 16 and 0 <= int(cc) <= 127):
                        self.midi_bindings[f"{int(channel)}:{int(cc)}"] = key
        except (OSError, ValueError, TypeError, AttributeError) as error:
            self._feedback(f"Cannot read MIDI mappings · {error}")
        self._refresh_midi()
        self._show_mappings()
        self._sync_controls(sync_text=False)
        if self.args.input_device or self.args.output_device:
            self._remember(input_device=self._chosen_device_name("mic-device"),
                           output_device=self._chosen_device_name("out-device"))

    def on_unmount(self):
        self.stopping.set()
        self._close_midi()
        self._flush_preferences()

    def on_resize(self, event):
        self.screen.set_class(event.size.width < 72, "compact")

    def _remember(self, **choices):
        if self.settings.mirror:
            choices.setdefault("last_mirror_mode", self.settings.mirror_mode)
        self.preferences = replace(self.preferences, settings=self.settings, **choices)
        self._preferences_dirty = True
        if self._preferences_timer is not None:
            self._preferences_timer.stop()
        self._preferences_timer = self.set_timer(0.35, self._save_preferences)

    def _flush_preferences(self):
        if not self._preferences_dirty:
            return
        try:
            write_json(self.preferences_file, asdict(self.preferences))
        except OSError as error:
            return error
        self._preferences_dirty = False

    def _save_preferences(self):
        self._preferences_timer = None
        error = self._flush_preferences()
        if error is not None:
            self._feedback(f"Could not save Studio settings · {error}")

    def _chosen_device_name(self, key):
        return self.device_names.get(key, {}).get(self.query_one(f"#{key}", Select).value, "")

    def _show_idle_mirror(self):
        mode = self.settings.mirror_mode
        labels = {MirrorMode.OFF: "", MirrorMode.LIVE: "Armed for live blend", MirrorMode.WAIT: "Armed · playback waits"}
        self.query_one("#mirror-status", Static).update(labels[mode])
        progress = self.query_one("#mirror-progress", ProgressBar)
        progress.display = self.settings.mirror
        progress.update(progress=0)

    def _feedback(self, text):
        feedback = self.query_one("#feedback", Static)
        feedback.update(text)
        feedback.display = bool(text)

    def _user_options(self):
        select = self.query_one("#user-presets", Select)
        with select.prevent(Select.Changed):
            select.set_options([(Text(title), title) for title in self.user])
            select.value = Select.NULL

    def _show_numeric_value(self, field):
        widget = self.query_one(f"#{field.key}")
        value = field.read(self.settings)
        if isinstance(widget, Slider):
            if field is HOLD:
                widget.maximum = max(field.high, value)
            widget.value = value
        else:
            with widget.prevent(Select.Changed):
                widget.value = value

    def _set_numeric_value(self, field, value):
        self.settings = field.update(self.settings, value)
        self._show_numeric_value(field)
        self._remember()

    def _sync_controls(self, *, sync_text=True):
        for field in FIELDS.values():
            self._show_numeric_value(field)
        if sync_text:
            self.query_one("#prompt", Input).value = self.settings.controls.prompt
            self.query_one("#reference", Input).value = self.settings.reference
        for name, value in (("factory", self.settings.preset), ("role", self.settings.controls.role or "masked")):
            widget = self.query_one(f"#{name}", Select)
            with widget.prevent(Select.Changed):
                widget.value = value
        self.query_one(f"#mirror-{self.settings.mirror_mode}", RadioButton).value = True
        self.query_one("#mirror-progress", ProgressBar).display = self.settings.mirror
        widget = self.query_one("#mirror-role", Switch)
        with widget.prevent(Switch.Changed):
            widget.value = self.settings.controls.mirror_obeys_role
        self._style_changed()
        if self.phase == "idle":
            self._show_idle_mirror()
        self._sync_transport()

    def _style_changed(self):
        if self.phase == "idle":
            kind, value, _ = self.settings.source
            label = "" if kind == "preset" else f"Reference · {value}" if kind == "audio" else "Text style" if value else "Unconditioned"
            self.query_one("#style", Static).update(label)

    def _sync_style_selection(self, *, update_role=False):
        for key in ("variant", "sub_variant", "detail_variant"):
            self._show_numeric_value(FIELDS[key])
        factory = self.query_one("#factory", Select)
        with factory.prevent(Select.Changed):
            factory.value = self.settings.preset
        if update_role:
            role = self.query_one("#role", Select)
            with role.prevent(Select.Changed):
                role.value = self.settings.controls.role or "masked"
        self.query_one("#reference", Input).value = self.settings.reference
        self._style_changed()
        self._sync_transport()

    def _set_style(self, entry):
        value = self.query_one(f"#{entry}", Input).value.strip()
        if entry == "reference":
            value = value.strip('\"')
            self.settings = replace(self.settings, reference=value, preset="")
        else:
            self.settings = replace(self.settings, reference="", preset="",
                                    controls=replace(self.settings.controls, prompt=value))
        self.settings = replace(self.settings, variant=0, sub_variant=0, detail_variant=0,
                                style_revision=self.settings.style_revision + 1)
        self._sync_style_selection()
        self._remember()

    @on(Select.Changed)
    def select_changed(self, event):
        key, value = event.select.id, event.value
        if value is Select.NULL or value != event.select.value:
            return
        if key == "factory":
            controls = self.settings.controls
            if value:
                controls = replace(controls, role=self.factory[value].role)
            self.settings = replace(self.settings, preset=value, reference="", controls=controls,
                                    variant=0, sub_variant=0, detail_variant=0)
            self._sync_style_selection(update_role=bool(value))
            self._remember()
        elif key == "role":
            self.settings = replace(self.settings, controls=replace(self.settings.controls,
                                                                    role=None if value == "masked" else value))
            self._remember()
        elif key in RESOLUTION_FIELDS:
            self._set_numeric_value(FIELDS[key], value)
        elif key in ("mic-device", "out-device"):
            preference = "input_device" if key == "mic-device" else "output_device"
            self._remember(**{preference: self.device_names.get(key, {}).get(value, "")})
        elif key == "user-presets":
            saved = self.user[value]
            mix = replace(saved.mix, alignment_ms=self.settings.mix.alignment_ms, buffer_ms=self.settings.mix.buffer_ms)
            self.settings = replace(saved, mix=mix, style_revision=self.settings.style_revision + 1)
            self.query_one("#preset-name", Input).value = value
            self._sync_controls()
            with event.select.prevent(Select.Changed):
                event.select.value = Select.NULL
            self._feedback(f"Loaded {value}")
            self._remember(preset_name=value)
        elif key == "midi-port":
            self._open_midi(value)
            if value != -2:
                self._remember(midi_port=self.midi_ports[value] if value >= 0 else "")
        elif key == "midi-target":
            self._remember(midi_target=value)

    @on(RadioSet.Changed, "#mirror-mode")
    def mirror_changed(self, event):
        if event.pressed is not event.radio_set.pressed_button:
            return
        mode = MirrorMode(event.pressed.id.removeprefix("mirror-"))
        if mode != self.settings.mirror_mode:
            self.settings = replace(self.settings, mirror_mode=mode)
            self.query_one("#mirror-progress", ProgressBar).display = self.settings.mirror
            if self.phase == "idle":
                self._show_idle_mirror()
            self._remember()

    @on(TabbedContent.TabActivated, "#technical")
    def technical_tab_changed(self, event):
        if event.pane.id in TECHNICAL_TABS and event.pane.id != self.preferences.settings_tab:
            self._remember(settings_tab=event.pane.id)

    @on(Switch.Changed)
    def toggle_changed(self, event):
        if event.value != event.switch.value:
            return
        if event.switch.id == "mirror-role":
            self.settings = replace(self.settings, controls=replace(self.settings.controls, mirror_obeys_role=event.value))
            self._remember()

    @on(Input.Changed)
    def input_changed(self, event):
        preference = {"prompt": "prompt_draft", "reference": "reference_draft", "preset-name": "preset_name"}.get(event.input.id)
        if preference is not None and event.value == event.input.value:
            self._remember(**{preference: event.value})

    @on(Slider.Changed)
    def slider_changed(self, event):
        if event.value == event.slider.value:
            self.settings = FIELDS[event.slider.id].update(self.settings, event.value)
            self._remember()

    @on(Input.Submitted)
    def input_submitted(self, event):
        key = event.input.id
        if key in ("prompt", "reference"):
            self._set_style(key)
        elif key == "preset-name":
            self._save_preset()

    @on(Button.Pressed)
    def button_pressed(self, event):
        key = event.button.id
        if key == "transport":
            self.action_transport()
        elif key == "settings-toggle":
            self.action_settings()
        elif key in ("apply-prompt", "apply-reference"):
            self._set_style(key.removeprefix("apply-"))
        elif key == "save-preset":
            self._save_preset()
        elif key == "calibrate" and self.phase == "idle":
            self._launch("calibrating", "Measuring loopback…", self._calibrate, *self._devices())
        elif key == "preview" and self.phase == "idle" and self.settings.preset:
            self._launch("preview", "Playing factory preview…", self._preview, self.settings.preset, self._devices()[1])
        elif key == "midi-refresh":
            self._refresh_midi()
        elif key == "midi-learn":
            if self.midi_in is not None and self.midi_in.is_port_open():
                self.midi_learn = self.query_one("#midi-target", Select).value
                self._feedback(f"Move a MIDI knob or fader for {FIELDS[self.midi_learn].title}")
            else:
                self._feedback("Choose a MIDI input before learning a control")
        elif key == "midi-clear":
            target = self.query_one("#midi-target", Select).value
            self.midi_learn = None
            self._save_mappings({key: value for key, value in self.midi_bindings.items() if value != target})

    def _save_preset(self):
        name_input = self.query_one("#preset-name", Input)
        name = name_input.value.strip()
        if not name or self.user_load_error:
            self._feedback("Enter a preset name" if not name else f"Cannot write presets · {self.user_load_error}")
            return
        presets = self.user | {name: self.settings}
        try:
            write_user_presets(self.user_file, presets)
        except OSError as error:
            self._feedback(f"Cannot save preset · {error}")
            return
        self.user = presets
        self._user_options()
        self._remember(preset_name=name)
        self._feedback(f"Saved {name}")

    def _devices(self):
        devices = []
        for key in ("mic-device", "out-device"):
            value = self.query_one(f"#{key}", Select).value
            devices.append(self._chosen_device_name(key) if value == "unavailable" else value or None)
        return tuple(devices)

    def _publish(self, kind, value=None):
        self.post_message(StudioEvent(kind, value))

    def _launch(self, phase, status, task, *args):
        self.phase = phase
        self.stopping.clear()
        self.query_one("#status", Static).update(status)
        self._feedback("")
        self._sync_transport()

        def run():
            try:
                with wasapi_thread():
                    task(*args)
            except AudioDeviceError as error:
                self._publish("device-error", error)
            except Exception as error:
                self._publish("error", str(error))
            finally:
                self._publish("idle")

        self.run_worker(run, thread=True, exit_on_error=False)

    def _live(self, input_device, output_device):
        devices = resolve_live_devices(input_device, output_device)
        with open_live_stream(*devices, start=False) as (stream, bridge):
            if self.worker_model is None and not self.stopping.is_set():
                self._publish("status", "Loading MRT3 on CUDA…")
                self.worker_model = InferenceWorker(self.args.assets, self.args.community)
            if not self.stopping.is_set():
                live = StudioSession(self.worker_model, self.factory, lambda: self.settings, self._publish)
                live.run(stream, bridge, devices, self.stopping.is_set, seed=self.args.seed,
                         window_encoder=self.args.window_encoder)

    def _preview(self, preset, output_device):
        import sounddevice as sd
        from .live import _select_device, _wasapi

        source = files("wingenta").joinpath("data", "previews", f"{preset}.ogg")
        with source.open("rb") as file:
            samples, rate = sf.read(file, dtype="float32", always_2d=True)
        divisor = gcd(rate, SAMPLE_RATE)
        samples = resample_poly(samples, SAMPLE_RATE // divisor, rate // divisor, axis=0)
        _, host = _wasapi(sd)
        output = _select_device(sd, host, output_device, "output", 2)
        with audio_device_errors(output=output):
            with sd.OutputStream(device=output[0], channels=samples.shape[1], dtype="float32", samplerate=SAMPLE_RATE,
                                 extra_settings=sd.WasapiSettings(auto_convert=True)) as stream:
                for start in range(0, len(samples), SAMPLE_RATE // 20):
                    if self.stopping.is_set():
                        stream.abort()
                        break
                    stream.write(samples[start : start + SAMPLE_RATE // 20] * self.settings.mix.gain)

    def _calibrate(self, input_device, output_device):
        measured, reported = measure_loopback(input_device, output_device, log=lambda *args, **kwargs: None)
        self._publish("calibrated", (measured, reported - measured))

    def _sync_transport(self):
        busy = self.phase != "idle"
        transport = self.query_one("#transport", Button)
        transport.label = "▶ Start" if not busy else "Stopping…" if self.phase == "stopping" else "■ Stop"
        transport.disabled = self.phase in ("stopping", "calibrating")
        transport.variant = "error" if busy else "success"
        for key in ("mic-device", "out-device", "alignment_ms", "buffer_ms", "calibrate"):
            self.query_one(f"#{key}").disabled = busy
        self.query_one("#preview", Button).disabled = busy or not self.settings.preset

    def action_transport(self):
        if self.phase == "idle":
            self._launch("starting", "Starting audio…", self._live, *self._devices())
        elif self.phase in ("starting", "running", "preview"):
            self.stopping.set()
            self.phase = "stopping"
            self._sync_transport()
            self.query_one("#status", Static).update("Stopping…")

    def action_mirror(self):
        mode = MirrorMode.OFF if self.settings.mirror else MirrorMode(self.preferences.last_mirror_mode)
        self.query_one(f"#mirror-{mode}", RadioButton).value = True

    def _open_settings(self, tab=None):
        self.query_one("#workspace", ContentSwitcher).current = "technical"
        self.query_one("#settings-toggle", Button).label = "Dashboard"
        if tab is not None:
            self.query_one("#technical", TabbedContent).active = tab
        self.query_one("#technical Tabs").focus()

    def action_settings(self):
        workspace = self.query_one("#workspace", ContentSwitcher)
        if workspace.current == "technical":
            self.action_dashboard()
        else:
            self._open_settings()

    def action_dashboard(self):
        workspace = self.query_one("#workspace", ContentSwitcher)
        workspace.current = "dashboard"
        self.query_one("#settings-toggle", Button).label = "Settings"

    async def action_quit(self):
        self.stopping.set()
        self._save_preferences()
        await super().action_quit()

    def action_mic_guidance(self, change):
        field = FIELDS["cfg_audio"]
        value = round(min(field.high, max(field.low, field.read(self.settings) + change)), 2)
        self._set_numeric_value(field, value)

    def _meters(self, values):
        if self.phase == "running":
            waiting = values.get("waiting", False)
            status = self.query_one("#status", Static)
            status.set_class(waiting, "waiting")
            status.set_class(values["playing"], "on-air")
            status.update("Waiting for Mirror" if waiting else "Accompanying" if values["playing"] else "Listening")
        for key in ("mic", "output"):
            level = 20 * log10(max(1e-6, values[key]))
            self.query_one(f"#{key}-db", Static).update(f"{level:.0f} dBFS" if level > -120 else "−∞ dBFS")
            self.query_one(f"#{key}-meter", ProgressBar).update(progress=max(0, level + 60))
        inference = self.query_one("#inference-stat", Static)
        inference.update(f"◷ {values['mean']:.1f}/{values['p95']:.1f} ms" if values["mean"] else "◷ — ms")
        inference.set_class(values["mean"] >= 40, "alert")
        missed = self.query_one("#missed-stat", Static)
        missed.update(f"⊘ {values['missed_ms']:.0f} ms")
        missed.set_class(values["missed_ms"] > 0, "alert")
        drops = self.query_one("#drops-stat", Static)
        drops.update(f"↓{values['capture_drops']} ↷{values['late_frames']} ↑{values['output_drops']}")
        drops.set_class(values["drops"] > 0, "alert")
        flags = self.query_one("#flags-stat", Static)
        flags.update(f"⚑{values['device_errors']}")
        flags.set_class(values["device_errors"] > 0, "alert")

    @on(StudioEvent)
    def studio_event(self, event):
        kind, value = event.kind, event.value
        if kind == "status" and self.phase != "stopping":
            self.query_one("#status", Static).update(value)
        elif kind == "running" and self.phase != "stopping":
            self.phase = "running"
            self.query_one("#status", Static).update("Listening")
        elif kind == "meters":
            self._meters(value)
        elif kind == "style":
            self.query_one("#style", Static).update(value)
        elif kind == "mirror":
            self.query_one("#mirror-status", Static).update("" if value == "Off" else value)
        elif kind == "mirror-progress":
            self.query_one("#mirror-progress", ProgressBar).update(progress=value)
        elif kind == "notice":
            self._feedback(value)
        elif kind == "device-error":
            self._open_settings("audio")
            self._feedback(str(value))
            if value.direction:
                selector = "mic-device" if value.direction == "input" else "out-device"
                self.call_after_refresh(self.query_one(f"#{selector}").focus)
        elif kind == "error":
            self._feedback(value)
        elif kind == "calibrated":
            measured, adjustment = value
            if -150 <= adjustment <= 150:
                self._set_numeric_value(FIELDS["alignment_ms"], round(adjustment, 1))
                self._feedback(f"Loopback {measured:.1f} ms · alignment set to {adjustment:+.1f} ms")
            else:
                self._feedback(f"Loopback {measured:.1f} ms · correction {adjustment:+.1f} ms is outside the live range")
        elif kind == "midi":
            self._midi_cc(*value)
        elif kind == "idle":
            self.phase = "idle"
            status = self.query_one("#status", Static)
            status.remove_class("waiting", "on-air")
            status.update("Ready")
            self._show_idle_mirror()
            for key in ("mic", "output"):
                self.query_one(f"#{key}-db", Static).update("−∞ dBFS")
                self.query_one(f"#{key}-meter", ProgressBar).update(progress=0)
            self._sync_transport()

    def _close_midi(self):
        if self.midi_in is not None and self.midi_in.is_port_open():
            self.midi_in.cancel_callback()
            self.midi_in.close_port()
        self.midi_learn = None

    def _refresh_midi(self):
        import rtmidi

        self._close_midi()
        try:
            if self.midi_in is None:
                self.midi_in = rtmidi.MidiIn()
            self.midi_ports = list(self.midi_in.get_ports())
            ports = self.midi_ports
            remembered = self.preferences.midi_port
            options = [("Disconnected", -1), *[(title, index) for index, title in enumerate(ports)]]
            value = -1
            if remembered:
                if remembered in ports:
                    value = ports.index(remembered)
                else:
                    value = -2
                    options.append((f"Unavailable · {remembered}", value))
            select = self.query_one("#midi-port", Select)
            with select.prevent(Select.Changed):
                select.set_options(options)
                select.value = value
            if value >= 0:
                self._open_midi(value)
        except (RuntimeError, rtmidi.RtMidiError) as error:
            self._feedback(f"Cannot list MIDI inputs · {error}")

    def _open_midi(self, port):
        import rtmidi

        self._close_midi()
        if port < 0 or self.midi_in is None:
            return
        try:
            self.midi_in.open_port(port)
            self.midi_in.set_callback(self._midi_message)
        except (RuntimeError, rtmidi.RtMidiError) as error:
            self._feedback(f"Cannot open MIDI input · {error}")

    def _midi_message(self, event, _data):
        message, _ = event
        if len(message) == 3 and message[0] & 0xF0 == 0xB0:
            self._publish("midi", (message[0] & 0x0F, message[1], message[2]))

    def _midi_cc(self, channel, cc, value):
        address = f"{channel + 1}:{cc}"
        if self.midi_learn:
            target = self.midi_learn
            self.midi_learn = None
            self._save_mappings(self.midi_bindings | {address: target})
        field = FIELDS.get(self.midi_bindings.get(address))
        if field is not None:
            level = field.low + (field.high - field.low) * value / 127
            self._set_numeric_value(field, round(level) if field.integer else round(level, 3))

    def _save_mappings(self, bindings):
        try:
            write_json(self.midi_file, bindings)
        except OSError as error:
            self._feedback(f"Cannot save MIDI mappings · {error}")
            return
        self.midi_bindings = bindings
        self._feedback("")
        self._show_mappings()

    def _show_mappings(self):
        rows = []
        for address, key in self.midi_bindings.items():
            channel, cc = address.split(":")
            rows.append(f"Channel {channel} · CC {cc} → {FIELDS[key].title}")
        self.query_one("#midi-mappings", Static).update("\n".join(rows))
