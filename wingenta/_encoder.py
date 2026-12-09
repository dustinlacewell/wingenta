"""Incremental SpectroStream encoder using the community codec weights and blocks."""

import torch
from torch.nn import functional as F
from mrt3_torch.spectrostream import (
    CHANNEL_SPLITS, FRAME_LENGTH, FRAME_STEP, RATIOS, _hann_window,
    _semicausal_pad, _sym_freq_pad,
)
from mrt3_torch.spectrostream_encoder import SpectroStreamEncoder


class StreamingEncoder(SpectroStreamEncoder):
    """Consume one 40 ms block and emit features for the previous block."""

    def __init__(self, encoder, device, *, mono_input=False):
        super().__init__(dict(encoder.w.items()))
        self._hann = torch.as_tensor(_hann_window(FRAME_LENGTH), device=device)
        self._mono_input = mono_input
        self.reset()

    def reset(self):
        self._previous = None
        self._history = {}

    def _conv(self, x, prefix, kh, kw, strides=(1, 1)):
        # Complete groups of four STFT hops reach the first layer. The two
        # time-downsampling layers receive four and two hops, respectively.
        # This keeps the stride phase fixed and puts the right lookahead
        # inside the current group. Only left convolution context is cached.
        history_size, _ = _semicausal_pad(kh, strides[0])
        key = (self._group, prefix)
        history = self._history.get(key)
        if history is None:
            history = x.new_zeros(x.shape[0], x.shape[1], history_size, x.shape[3])
        context = torch.cat((history, x), dim=2)
        self._history[key] = context[:, :, context.shape[2] - history_size :, :]
        left, right = _sym_freq_pad(kw, strides[1])
        weight = self._g(prefix + "/conv/kernel").permute(3, 2, 0, 1)
        bias = self._g(prefix + "/conv/bias")
        return F.conv2d(F.pad(context, (left, right)), weight, bias, stride=strides)

    def step(self, frame):
        if self._mono_input:
            frame = frame[:, :1]
        previous, self._previous = self._previous, frame
        if previous is None:
            return None
        return self.encode_pair(previous, frame)

    def encode_pair(self, previous, frame):
        # The reverse-causal STFT needs the first hop of the new audio block
        # to finish the last STFT window of the preceding block.
        pcm = torch.cat((previous, frame[: FRAME_LENGTH - FRAME_STEP]))
        windows = pcm.unfold(0, FRAME_LENGTH, FRAME_STEP).transpose(1, 2)
        spectrum = torch.fft.rfft(windows * self._hann[None, :, None], dim=1)
        bins = torch.view_as_real(spectrum[:, :-1]).flatten(-2)
        x = bins.permute(2, 0, 1).unsqueeze(0).contiguous()

        # Both channel groups use the same weights. Live capture duplicates mono samples.
        if self._mono_input:
            self._group = 0
            group = self._group_stack(x)
            groups = (group, group)
        else:
            groups = []
            for index, group in enumerate(torch.chunk(x, CHANNEL_SPLITS, dim=1)):
                self._group = index
                groups.append(self._group_stack(group))
        self._group = CHANNEL_SPLITS
        x = torch.cat(groups, dim=1)
        strides = RATIOS[6]
        kernel = tuple(max(3, 2 * stride) for stride in strides)
        x = self._bottleneck(self._block(x, "encoder_6", strides, kernel), "bottleneck")
        # Keep the checkpoint's frequency-major projection ordering.
        b, c, t, f = x.shape
        h = x.permute(0, 2, 3, 1).reshape(b, t, f * c).transpose(1, 2).unsqueeze(-1)
        main = self._conv1x1(h, "output_convs/conv1x1_last")
        shortcut = self._conv1x1(F.elu(h), "output_convs/shortcut_layer/conv1x1_b1")
        shortcut = self._conv1x1(F.elu(shortcut), "output_convs/shortcut_layer/conv1x1_b2")
        return (main + shortcut).squeeze(-1).transpose(1, 2)
