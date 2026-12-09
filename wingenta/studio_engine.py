"""Live studio settings and background MusicCoCa inference."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from enum import StrEnum
from importlib.resources import files
import json
from math import gcd
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf

from .inference import FRAME_SAMPLES, SAMPLE_RATE, Controls, PreparedControls, mask_style
from .live import LiveMix, _run_stream

STYLE_RATE = 16_000
STYLE_SECONDS = 10
MIRROR_PREROLL = 8
FRAMES_PER_SECOND = SAMPLE_RATE // FRAME_SAMPLES


@dataclass(frozen=True)
class FactoryPreset:
    title: str
    tokens: tuple[int, ...]
    roles: tuple[str, ...]

    @property
    def role(self):
        return "+".join(self.roles) or None


def factory_presets():
    source = files("wingenta").joinpath("data", "google-presets.json")
    return {
        item["id"]: FactoryPreset(item["title"], tuple(item["tokens"]),
                                  tuple(item.get("roles", ("bass", "drums", "other"))))
        for group in json.loads(source.read_text(encoding="utf-8")) for item in group["presets"]
    }


class MirrorMode(StrEnum):
    OFF = "off"
    LIVE = "live"
    WAIT = "wait"


@dataclass(frozen=True)
class StudioSettings:
    controls: Controls
    mix: LiveMix = LiveMix()
    preset: str = ""
    reference: str = ""
    mirror_mode: MirrorMode = MirrorMode.OFF
    variant: int = 0
    sub_variant: int = 0
    detail_variant: int = 0
    style_revision: int = 0

    def __post_init__(self):
        if any(not isinstance(value, int) or not 0 <= value <= 1023
               for value in (self.variant, self.sub_variant, self.detail_variant)):
            raise ValueError("Style variants must be integers from 0 to 1023")

    @property
    def mirror(self):
        return self.mirror_mode != MirrorMode.OFF

    @property
    def source(self):
        if self.preset:
            return "preset", self.preset, self.style_revision
        if self.reference.strip():
            return "audio", self.reference.strip(), self.style_revision
        return "text", self.controls.prompt.strip(), self.style_revision


def _read_settings(entry):
    entry = dict(entry)
    old_mirror = entry.pop("mirror", False)
    entry["mirror_mode"] = MirrorMode(entry.get("mirror_mode", MirrorMode.LIVE if old_mirror else MirrorMode.OFF))
    entry["controls"] = Controls(**entry["controls"])
    entry["mix"] = LiveMix(**entry["mix"])
    return StudioSettings(**entry)


@dataclass(frozen=True)
class StudioPreferences:
    settings: StudioSettings
    input_device: str = ""
    output_device: str = ""
    midi_port: str = ""
    midi_target: str = "cfg_audio"
    last_mirror_mode: str = MirrorMode.LIVE
    preset_name: str = ""
    prompt_draft: str | None = None
    reference_draft: str | None = None
    settings_tab: str = "audio"


def read_preferences(path, defaults):
    if not path.exists():
        return defaults
    data = json.loads(path.read_text(encoding="utf-8"))
    values = {key: data[key] for key in ("input_device", "output_device", "midi_port", "midi_target", "last_mirror_mode",
                                        "preset_name", "prompt_draft", "reference_draft", "settings_tab")
              if isinstance(data.get(key), str)}
    return replace(defaults, settings=_read_settings(data["settings"]), **values)


def read_user_presets(path):
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {name: _read_settings(entry) for name, entry in data.items()}


def write_user_presets(path, presets):
    write_json(path, {name: asdict(replace(value, style_revision=0)) for name, value in presets.items()})


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
    try:
        temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _reference_audio(path):
    with sf.SoundFile(Path(path).expanduser()) as file:
        rate = file.samplerate
        samples = file.read(STYLE_SECONDS * rate, dtype="float32", always_2d=True)
    if not samples.size or not np.isfinite(samples).all():
        raise ValueError("Style reference needs finite audio")
    return _resample_style(samples.mean(axis=1), rate)


def _resample_style(samples, rate):
    divisor = gcd(rate, STYLE_RATE)
    return resample_poly(samples, STYLE_RATE // divisor, rate // divisor)[:, None]


class _Mirror:
    """Keep a rolling microphone window and smooth recent unit embeddings."""

    def __init__(self):
        self.frames = np.zeros((STYLE_SECONDS * FRAMES_PER_SECOND, FRAME_SAMPLES), dtype=np.float32)
        self.embeddings = deque(maxlen=30)
        self.count = 0
        self.tokens = None
        self.failed = False

    def append(self, samples):
        self.frames[self.count % len(self.frames)] = samples
        self.count += 1

    def snapshot(self):
        end = self.count % len(self.frames)
        return np.concatenate((self.frames[end:], self.frames[:end])).ravel()

    def encode(self, worker, samples):
        if np.sqrt(np.mean(np.square(samples))) < 0.005:
            return None
        peak = float(np.max(np.abs(samples)))
        embedding = worker.audio_style(_resample_style(samples * min(16.0, 0.95 / peak), SAMPLE_RATE), STYLE_RATE)
        self.embeddings.append(embedding)
        weights = np.geomspace(0.1, 1.0, 30)[-len(self.embeddings):]
        mean = np.average(self.embeddings, axis=0, weights=weights).astype(np.float32)
        norm = np.linalg.norm(mean)
        return worker.quantize_style(mean / norm) if norm else None


class StudioSession:
    """Apply UI snapshots on the inference thread and prepare styles on a CPU worker."""

    def __init__(self, worker, presets, settings, publish):
        self.worker = worker
        self.presets = presets
        self.settings = settings
        self.publish = publish
        self.style = None
        self.style_requested = None
        self.style_job = None
        self.mirror = None
        self.mirror_job = None
        self.applied = None

    def _prepare_style(self, source):
        kind, value, _ = source
        if kind == "preset":
            return self.presets[value].tokens
        if not value:
            return None
        if kind == "text":
            return self.worker.text_style(value)
        samples = _reference_audio(value)
        return self.worker.quantize_style(self.worker.audio_style(samples, STYLE_RATE))

    def _report_style(self, source):
        kind, value, _ = source
        label = self.presets[value].title if kind == "preset" else Path(value).name if kind == "audio" else value
        self.publish("style", f"Style · {label or 'Unconditioned'}")

    def _controls(self, settings):
        controls = settings.controls
        tokens = self.style
        if tokens and (settings.variant or settings.sub_variant or settings.detail_variant):
            secondary = settings.variant + settings.sub_variant
            offsets = (0, settings.variant, secondary, secondary + settings.detail_variant)
            tokens = tuple((token + offsets[min(index, 3)]) % 1024 if token >= 0 else -1
                           for index, token in enumerate(tokens))
        live = self.mirror.tokens if self.mirror and controls.mirror_resolution else None
        return PreparedControls(controls, mask_style(tokens, controls.style_resolution),
                                mask_style(live, controls.mirror_resolution))

    def _poll_styles(self, settings, executor):
        source = settings.source
        if self.style_job is not None and self.style_job[1].done():
            requested, future = self.style_job
            self.style_job = None
            if requested == source:
                self.style_requested = source
                try:
                    self.style = future.result()
                except Exception as error:
                    self.publish("style", f"Style error · {error}")
                else:
                    self._report_style(source)
        if source != self.style_requested and (source[0] == "preset" or not source[1]):
            self.style_requested = source
            self.style = self._prepare_style(source)
            self._report_style(source)
        elif source != self.style_requested and self.style_job is None:
            self.style_requested = source
            self.style_job = (source, executor.submit(self._prepare_style, source))
            self.publish("style", "Preparing style…")

        if settings.mirror != (self.mirror is not None):
            self.mirror = _Mirror() if settings.mirror else None
            self.publish("mirror", f"Listening · {MIRROR_PREROLL} s" if self.mirror else "Off")
            self.publish("mirror-progress", 0)
        if self.mirror_job is not None and self.mirror_job[1].done():
            mirror, future = self.mirror_job
            self.mirror_job = None
            if mirror is self.mirror:
                try:
                    tokens = future.result()
                except Exception as error:
                    mirror.failed = True
                    self.publish("mirror", "Analysis unavailable")
                    self.publish("notice", f"Mirror · {error}")
                else:
                    if tokens is not None:
                        first = mirror.tokens is None
                        mirror.tokens = tokens
                        if first:
                            self.publish("mirror", "Following input")
                    elif mirror.tokens is None:
                        self.publish("mirror", "Waiting for stronger input")

    def ready_to_play(self):
        return self.settings().mirror_mode != MirrorMode.WAIT or (self.mirror is not None and self.mirror.tokens is not None)

    def run(self, stream, bridge, devices, stopping, *, seed=0, window_encoder=False):
        settings = self.settings()
        self.style_requested = settings.source
        try:
            self.style = self._prepare_style(settings.source)
        except Exception as error:
            self.publish("style", f"Style error · {error}")
        else:
            self._report_style(settings.source)
        if stopping():
            return
        self.publish("status", "Warming up the CUDA session…")
        self.applied = self._controls(settings)
        session = self.worker.start_session(self.applied, seed=seed, window_encoder=window_encoder, mono_input=True)
        if stopping():
            return

        with ThreadPoolExecutor(max_workers=1) as executor:
            def poll():
                current = self.settings()
                self._poll_styles(current, executor)
                prepared = self._controls(current)
                if prepared != self.applied:
                    session.set_controls(prepared)
                    self.applied = prepared
                return current.mix

            def on_input(samples):
                mirror = self.mirror
                if mirror is None or mirror.failed:
                    return
                mirror.append(samples)
                if mirror.count % FRAMES_PER_SECOND:
                    return
                seconds = mirror.count // FRAMES_PER_SECOND
                if seconds <= MIRROR_PREROLL:
                    self.publish("mirror-progress", seconds)
                    if seconds < MIRROR_PREROLL:
                        self.publish("mirror", f"Listening · {MIRROR_PREROLL - seconds} s")
                if seconds >= MIRROR_PREROLL and self.style_job is None and self.mirror_job is None:
                    if mirror.tokens is None:
                        self.publish("mirror", "Analyzing input…")
                    self.mirror_job = (mirror, executor.submit(mirror.encode, self.worker, mirror.snapshot()))

            stream.start()
            try:
                self.publish("running", f"{devices[0][1]} → {devices[1][1]}")
                _run_stream(stream, bridge, session, mix=settings.mix, poll=poll, stopping=stopping,
                            meter=lambda values: self.publish("meters", values), on_input=on_input,
                            ready=self.ready_to_play,
                            log=lambda *args, **kwargs: None)
            finally:
                stream.stop()
