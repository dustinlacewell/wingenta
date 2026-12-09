"""Persistent models and independent 48 kHz stereo inference sessions."""

from dataclasses import dataclass
from functools import lru_cache
from importlib import import_module
import math
from pathlib import Path
import subprocess
import sys
from threading import Lock, RLock
from time import perf_counter

import numpy as np

SAMPLE_RATE = 48_000
FRAME_SAMPLES = 1_920
LATENCY_FRAMES = 2
ROLE_NAMES = ("bass", "drums", "other", "bass+drums", "bass+other", "drums+other", "bass+drums+other")
MODEL_REVISION = "d432ee581d834114ee99e1b11cca1b1d91f5b61b"
COMMUNITY_REVISION = "0996af4c382305798efb99f9a600962ef74dec51"
_CUDA_LOCK = Lock()


@dataclass(frozen=True)
class Controls:
    prompt: str = ""
    role: str | None = None
    temperature: float = 1.0
    top_k: int = 30
    cfg_style: float = 1.4
    cfg_audio: float = 0.6
    cfg_role: float = 3.6
    coherence: float = 1.0
    style_resolution: int = 6
    mirror_resolution: int = 6
    coarse_style: float = -0.7
    fine_style: float = -0.7
    cutoff: float = 3.0
    mirror_obeys_role: bool = False

    def __post_init__(self):
        if self.role is not None and self.role not in ROLE_NAMES:
            raise ValueError(f"Unknown MRT3 role: {self.role}")
        if not math.isfinite(self.temperature) or self.temperature < 0:
            raise ValueError("Temperature must be finite and nonnegative")
        if not isinstance(self.top_k, int) or not 1 <= self.top_k <= 1024:
            raise ValueError("Top-k must be an integer from 1 to 1024")
        if not -1 <= self.cfg_style <= 4 or not 0 <= self.cfg_audio <= 2 or not -1 <= self.cfg_role <= 4:
            raise ValueError("Style and role guidance must be in [-1, 4], and audio guidance in [0, 2]")
        if not 0 <= self.coherence <= 1:
            raise ValueError("Coherence must be in [0, 1]")
        for resolution in (self.style_resolution, self.mirror_resolution):
            if not isinstance(resolution, int) or not 0 <= resolution <= 12:
                raise ValueError("Style resolutions must be integers from 0 to 12")
        if not -1 <= self.coarse_style <= 1 or not -1 <= self.fine_style <= 1:
            raise ValueError("Mirror weights must be from -1 to 1")
        if not 0 <= self.cutoff <= 12:
            raise ValueError("Mirror cutoff must be from 0 to 12")


@dataclass(frozen=True)
class PreparedControls:
    controls: Controls
    style: tuple[int, ...] | None
    live_style: tuple[int, ...] | None = None


def mask_style(tokens, resolution):
    if tokens is None:
        return None
    return tokens[:resolution] + (-1,) * (len(tokens) - resolution)


def _load_community(checkout):
    checkout = Path(checkout).resolve()
    engine_file = checkout / "mrt3_torch" / "engine.py"
    if not engine_file.is_file():
        raise ValueError(f"Magenta Community source checkout is missing: {checkout}")
    try:
        revision = subprocess.check_output(
            ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError) as error:
        raise ValueError(f"Cannot verify the pinned Magenta Community checkout: {checkout}") from error
    if revision != COMMUNITY_REVISION:
        raise ValueError(f"Magenta Community checkout is at {revision}. Expected {COMMUNITY_REVISION}")
    sys.path.insert(0, str(checkout))
    try:
        engine = import_module("mrt3_torch.engine")
        musiccoca = import_module("magenta_rt.musiccoca")
    finally:
        sys.path.pop(0)
    if Path(engine.__file__).resolve() != engine_file or not Path(musiccoca.__file__).is_relative_to(checkout):
        raise ValueError("An MRT3 dependency was already imported from another checkout")
    if (engine.FRAME, engine.SAMPLE_RATE, engine.OUTPUT_DELAY_FRAMES) != (FRAME_SAMPLES, SAMPLE_RATE, LATENCY_FRAMES):
        raise ValueError("Unexpected frame contract in the Magenta Community engine")
    return musiccoca


class InferenceWorker:
    """Own shared weights and serialize CUDA access across its sessions."""

    def __init__(self, assets, community):
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("Wingenta needs CUDA-enabled PyTorch and an available NVIDIA GPU")
        assets = Path(assets).resolve()
        checkpoint = assets / "checkpoints" / "mrt3_base.safetensors"
        encoder = assets / "resources" / "spectrostream" / "encoder.safetensors"
        for file in (checkpoint, encoder):
            if not file.is_file():
                raise FileNotFoundError(f"Missing MRT3 asset: {file}")

        self._torch = torch
        self._gpu_lock = _CUDA_LOCK
        started = perf_counter()
        with self._gpu_lock:
            musiccoca = _load_community(community)
            from ._community import CommunitySession, load_models

            self._models = load_models(checkpoint, encoder)
            torch.cuda.synchronize()
        self.load_seconds = perf_counter() - started
        self._engine_type = CommunitySession
        self._style_lock = RLock()
        self._style_model = musiccoca.MusicCoCa(resource_dir=assets / "resources" / "musiccoca")
        self._waveform = musiccoca.audio.Waveform
        self._style_tokens = lru_cache(maxsize=32)(self._tokenize)
        self.device = torch.cuda.get_device_name()
        self.backend = f"PyTorch {torch.__version__} (CUDA {torch.version.cuda})"

    def _tokenize(self, prompt):
        embedding = self._style_model.embed(prompt, use_mapper=True)
        return self.quantize_style(embedding)

    def text_style(self, prompt):
        with self._style_lock:
            return self._style_tokens(prompt)

    def audio_style(self, samples, rate):
        with self._style_lock:
            return self._style_model.embed(self._waveform(samples, rate))

    def quantize_style(self, embedding):
        with self._style_lock:
            return tuple(self._style_model.tokenize(embedding).tolist())

    def prepare_controls(self, controls):
        """Resolve cached text tokens on the caller's control thread."""
        prompt = controls.prompt.strip()
        style = self.text_style(prompt) if prompt else None
        return PreparedControls(controls, mask_style(style, controls.style_resolution))

    def start_session(self, controls, *, seed=0, use_graph=True, window_encoder=False, profile=False, mono_input=False):
        """Start a session with stereo input, or set mono_input for identical left and right samples."""
        started = perf_counter()
        with self._gpu_lock:
            engine = self._engine_type(self._models, seed, window_encoder=window_encoder, profile=profile,
                                       mono_input=mono_input)
            engine.prepare(use_graph)
            session = InferenceSession(engine, self._gpu_lock, seed)
            session._reset()
            session._set_controls(controls)
            self._torch.cuda.synchronize()
        session.warmup_seconds = perf_counter() - started
        return session

    def memory_mib(self):
        cuda = self._torch.cuda
        return {name: amount / 2**20 for name, amount in (
            ("peak_allocated", cuda.max_memory_allocated()),
            ("allocated", cuda.memory_allocated()),
            ("reserved", cuda.memory_reserved()),
        )}


class InferenceSession:
    """Consumes arbitrary chunks and emits raw PCM in 40 ms blocks."""

    def __init__(self, engine, lock, seed):
        self._engine = engine
        self._lock = lock
        self._seed = seed

    def _reset(self):
        self._engine.reset()
        self._engine.generator.manual_seed(self._seed)
        self._pending = np.empty((0, 2), dtype=np.float32)
        self._input_samples = 0
        self._finished = False
        self.frame_seconds = []
        self.first_output_seconds = None
        self._started = None

    @property
    def stage_ms(self):
        return self._engine.stage_ms

    def reset(self, *, seed=None):
        """Reset codec buffers, model state and RNG, keeping current controls."""
        with self._lock:
            if seed is not None:
                self._seed = seed
            self._reset()

    def _set_controls(self, prepared):
        c = prepared.controls
        self._engine.set_controls(
            style=prepared.style, role=c.role, temperature=c.temperature,
            top_k=c.top_k, cfg_musiccoca=c.cfg_style, cfg_audio=c.cfg_audio, cfg_role=c.cfg_role,
            dad_alpha=c.coherence, live_style=prepared.live_style,
            coarse_style=c.coarse_style if prepared.live_style is not None else -0.7,
            fine_style=c.fine_style if prepared.live_style is not None else -0.7,
            cutoff=c.cutoff, mirror_obeys_role=c.mirror_obeys_role and prepared.live_style is not None,
        )

    def set_controls(self, prepared):
        """Apply prepared controls on the next complete input frame."""
        with self._lock:
            self._set_controls(prepared)

    def _process_frames(self, samples):
        output = np.empty_like(samples)
        for start in range(0, len(samples), FRAME_SAMPLES):
            selection = slice(start, start + FRAME_SAMPLES)
            started = perf_counter()
            if self._started is None:
                self._started = started
            output[selection] = self._engine.process(samples[selection])
            finished = perf_counter()
            self.frame_seconds.append(finished - started)
            if self._engine.frames_in == LATENCY_FRAMES + 1:
                self.first_output_seconds = finished - self._started
        return output

    def process(self, samples):
        samples = np.asarray(samples, dtype=np.float32)
        if samples.ndim != 2 or samples.shape[1] != 2 or not np.isfinite(samples).all():
            raise ValueError("Audio must be finite stereo samples with shape (samples, 2)")
        with self._lock:
            if self._finished:
                raise RuntimeError("Reset the session before processing more audio")
            self._input_samples += len(samples)
            if len(self._pending):
                samples = np.concatenate((self._pending, samples))
            end = len(samples) // FRAME_SAMPLES * FRAME_SAMPLES
            self._pending = samples[end:].copy()
            try:
                return self._process_frames(np.ascontiguousarray(samples[:end]))
            except Exception:
                self._finished = True
                raise

    def finish(self):
        """Pad the partial frame and flush the two codec frames with silence."""
        with self._lock:
            if self._finished:
                raise RuntimeError("This session has already been flushed")
            self._finished = True
            remainder = len(self._pending)
            if self._input_samples == 0:
                return self._pending
            flush_samples = LATENCY_FRAMES * FRAME_SAMPLES
            pad = FRAME_SAMPLES if remainder else 0
            tail = np.zeros((pad + flush_samples, 2), dtype=np.float32)
            tail[:remainder] = self._pending
            self._pending = np.empty((0, 2), dtype=np.float32)
            return self._process_frames(tail)[:remainder + flush_samples]
