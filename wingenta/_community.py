"""Session-local CUDA graph and sampler for the pinned Magenta Community engine.

The graph warm-up and model step are adapted from Magenta Community's
``mrt3_torch/engine.py`` at 0996af4c382305798efb99f9a600962ef74dec51.
Upstream code is available under Apache-2.0.
"""

from warnings import warn

import numpy as np
import torch
from mrt3_torch.engine import A2AEngine, ENCODER_WINDOW, FRAME, OUTPUT_GAIN
from mrt3_torch.mrt3 import MRT3Depthformer, jax_key_map
from mrt3_torch.spectrostream import DECODER_LOOKAHEAD, SpectroStreamDecoder, codes_to_embeddings
from mrt3_torch.spectrostream_encoder import load_spectrostream_encoder, rvq_encode
from safetensors import safe_open

from ._encoder import StreamingEncoder


def load_models(checkpoint, encoder_path, *, dtype=torch.bfloat16):
    # The reference loader holds a full FP32 CPU module and its state dict
    # while loading. Populate the model directly on CUDA, one tensor at a time.
    with torch.device("meta"):
        model = MRT3Depthformer().eval()
    key_map = jax_key_map(model.cfg)
    decoder_prefix = "params/soundstream/decoder/"
    parameters = {}
    decoder_weights = {}
    with safe_open(checkpoint, framework="pt", backend="pread") as weights:
        for key in weights.keys():
            if key in key_map:
                parameters[key_map[key]] = weights.get_tensor(key).to(device="cuda", dtype=dtype)
            elif key.startswith(decoder_prefix):
                decoder_weights[key.removeprefix(decoder_prefix)] = weights.get_tensor(key).cuda()
        quantizer = weights.get_tensor("params/soundstream/quantizer/embedding").cuda()
    model.load_state_dict(parameters, strict=True, assign=True)
    # These two nonpersistent index buffers are derived from the token layout.
    cfg = model.cfg
    model.mulan_offsets = torch.arange(cfg.musiccoca_levels, device="cuda") * cfg.musiccoca_vocab
    vocab_sizes = [spec.vocab for spec in cfg.regular for _ in range(spec.channels)]
    offsets = np.cumsum([0] + vocab_sizes[:-1])
    model.regular_offsets = torch.as_tensor(offsets, dtype=torch.long, device="cuda")
    model.requires_grad_(False)

    encoder = load_spectrostream_encoder(encoder_path).eval().cuda()
    decoder = SpectroStreamDecoder(decoder_weights).eval().cuda()
    return model, encoder, decoder, quantizer


class _CodecGraph:
    """Replay a codec step with the previous block's state at fixed addresses."""

    def __init__(self, step, state, stream):
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(stream):
            for _ in range(3):
                step(state)
            self.state = {key: value.clone() for key, value in state.items() if torch.is_tensor(value)}
        torch.cuda.current_stream().wait_stream(stream)
        with torch.cuda.graph(self.graph, stream=stream):
            next_state = state | self.state
            self.output = step(next_state)
            for key, buffer in self.state.items():
                buffer.copy_(next_state[key])

    def reset(self):
        for buffer in self.state.values():
            buffer.zero_()

    def replay(self):
        self.graph.replay()
        return self.output


class CommunitySession(A2AEngine):
    def __init__(self, models, seed, *, window_encoder, profile, mono_input):
        self.streaming_encoder = None
        self._encoder_graph = None
        self._decoder_graph = None
        self._mono_input = mono_input
        self.profile = profile
        super().__init__(*models, use_graph=False)
        self.generator = torch.Generator(device=self.device).manual_seed(seed)
        if not window_encoder:
            self.streaming_encoder = StreamingEncoder(self.enc, self.device, mono_input=mono_input)

    @torch.no_grad()
    def prepare(self, use_graph):
        # Reuse the upstream codec warm-up. Capture the model with this
        # session's generator so another session cannot advance its RNG.
        if self.streaming_encoder is None:
            super().capture()
        if use_graph:
            stream = torch.cuda.Stream(device=self.device)
            current = torch.cuda.current_stream(self.device)
            stream.wait_stream(current)
            with torch.cuda.stream(stream):
                self._body()
                self._body()
            current.wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            graph.register_generator_state(self.generator)
            with torch.cuda.graph(graph, stream=stream):
                self._body()
            self.graph = graph
            if self._mono_input and self.streaming_encoder is not None:
                try:
                    self._capture_codecs(stream)
                except RuntimeError as error:
                    self.streaming_encoder.reset()
                    warn(f"CUDA codec graphs are unavailable. Using the eager codec. {error}", RuntimeWarning)
        if self.streaming_encoder is not None:
            frame = np.zeros((FRAME, 2), np.float32)
            for _ in range(3):
                self.process(frame)

    def reset(self):
        super().reset()
        if self.streaming_encoder is not None:
            self.streaming_encoder.reset()
        if self._encoder_graph is not None:
            self._encoder_graph.reset()
            self._decoder_graph.reset()
        self.stage_ms = {name: [] for name in ("encoder", "model", "decoder")}

    def _capture_codecs(self, stream):
        self._codec_input = torch.zeros((FRAME, 1), device=self.device)

        def encode(state):
            self.streaming_encoder._history = state
            features = self.streaming_encoder.encode_pair(state["previous"], self._codec_input)
            state["previous"] = self._codec_input
            return rvq_encode(features, self.quant, self.audio_channels)[0, 0]

        def decode(state):
            return self._decode_tokens(self.s_frame[:1], state)

        stream.wait_stream(torch.cuda.current_stream())
        with torch.backends.cudnn.flags(allow_tf32=False):
            encoder = _CodecGraph(encode, {"previous": self._codec_input}, stream)
        decoder = _CodecGraph(decode, {"_warm": 0}, stream)
        self.streaming_encoder.reset()
        encoder.reset()
        decoder.reset()
        self._encoder_graph, self._decoder_graph = encoder, decoder

    def _body(self):
        frame, state = self.model.step(
            self.s_cond,
            self.state,
            self.s_temp,
            self.s_topk,
            self.s_alpha,
            forced=self.s_forced,
            generator=self.generator,
            guidance=self.s_guidance,
        )
        for key, buffer in self.state.items():
            buffer.copy_(state[key])
        self.s_frame.copy_(frame)

    def _encode(self, frame):
        if self._encoder_graph is not None:
            self._codec_input.copy_(torch.from_numpy(frame[:, :1]))
            if self.frames_in == 1:
                self._encoder_graph.state["previous"].copy_(self._codec_input)
                return None
            return self._encoder_graph.replay()

        x = torch.as_tensor(frame).to(self.device)
        if self.streaming_encoder is not None:
            features = self.streaming_encoder.step(x)
            if features is None:
                return None
        else:
            self.window = torch.cat((self.window, x))[-ENCODER_WINDOW * FRAME :]
            if self.frames_in < 2:
                return None
            features = self.enc.forward_features(self.window[None])[:, -2:-1]
        return rvq_encode(features, self.quant, self.audio_channels)[0, 0]

    def _decode_tokens(self, tokens, state):
        raw = (tokens - self.cfg.num_reserved_tokens) % self.cfg.codebook_size
        return self.dec.decode_streaming(codes_to_embeddings(raw, self.quant), state)

    def _decode(self, tokens):
        if self._decoder_graph is None:
            return self._decode_tokens(tokens, self.dec_state)
        audio = self._decoder_graph.replay()
        if self.frames_generated <= DECODER_LOOKAHEAD:
            # These blocks fill the convolution state before audible PCM starts.
            self._decoder_graph.state["_tail"].zero_()
            return audio[:, :0]
        return audio

    @torch.no_grad()
    def process(self, frame):
        self.frames_in += 1
        if self.profile:
            events = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
            events[0].record()
        # cuDNN can choose different TF32 kernels for clip and stream shapes.
        # Preserve FP32 RVQ decisions across those boundaries.
        with torch.backends.cudnn.flags(allow_tf32=False):
            codes = self._encode(frame)
        if codes is None:
            return np.zeros((FRAME, 2), np.float32)
        self.last_tokens = codes
        if self.profile:
            events[1].record()
        tokens = self._lm_step(codes)
        if self.profile:
            events[2].record()
        audio = self._decode(tokens)
        if self.profile:
            events[3].record()
            events[3].synchronize()
            for name, start, end in zip(self.stage_ms, events, events[1:]):
                self.stage_ms[name].append(start.elapsed_time(end))
        if audio.shape[1] == 0:
            return np.zeros((FRAME, 2), np.float32)
        if audio.shape != (1, FRAME, 2):
            raise RuntimeError(f"Unexpected decoder frame shape: {tuple(audio.shape)}")
        return (audio[0].float() * OUTPUT_GAIN).cpu().numpy()
