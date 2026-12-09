"""Bounded PCM exchange between the audio callback and the inference worker."""

import numpy as np

from .inference import FRAME_SAMPLES, SAMPLE_RATE


class FrameRing:
    """Single producer and single consumer on CPython, with preallocated PCM slots."""

    def __init__(self, capacity, channels):
        self.pcm = np.empty((capacity, FRAME_SAMPLES, channels), dtype=np.float32)
        self.positions = [0] * capacity
        self.epochs = [0] * capacity
        self.capacity = capacity
        self.read = 0
        self.written = 0

    def push(self, pcm, position, epoch=0):
        if self.written - self.read >= self.capacity:
            return False
        index = self.written % self.capacity
        self.pcm[index] = pcm
        self.positions[index] = position
        self.epochs[index] = epoch
        # Publish only after the copy, which can release the GIL.
        self.written += 1
        return True

    def take(self, into):
        if self.read == self.written:
            return None
        index = self.read % self.capacity
        into[:] = self.pcm[index]
        stamp = self.positions[index], self.epochs[index]
        self.read += 1
        return stamp

    def discard_before(self, position):
        """Drop overdue input while retaining the newest block for recovery."""
        read = cursor = self.read
        newest = self.written - 1
        while cursor < newest and self.positions[cursor % self.capacity] < position:
            cursor += 1
        self.read = cursor
        return cursor - read


class DuplexBridge:
    """Capture complete model blocks and play output at fixed sample positions."""

    def __init__(self):
        self.input = FrameRing(8, 1)
        self.output = FrameRing(16, 2)
        self.position = 0
        self.first_output = None
        self.capture_drops = 0
        self.output_drops = 0
        self.late_frames = 0
        self.played_samples = 0
        self.missed_samples = 0
        self.input_flags = 0
        self.output_flags = 0
        self._capture = np.empty((FRAME_SAMPLES, 1), dtype=np.float32)
        self._filled = 0
        self._epoch = 0
        self._playing = False
        self._last = np.zeros((1, 2), dtype=np.float32)
        self._fade_in = tuple(np.linspace(0, 1, n, dtype=np.float32)[:, None] for n in range(65))
        self._fade_out = tuple(np.linspace(1, 0, n, dtype=np.float32)[:, None] for n in range(65))

    def queue_output(self, pcm, position):
        if self.output.push(pcm, position):
            if self.first_output is None:
                self.first_output = position
        else:
            self.output_drops += 1

    def _capture_input(self, pcm, start):
        cursor = 0
        while cursor < len(pcm):
            count = min(FRAME_SAMPLES - self._filled, len(pcm) - cursor)
            self._capture[self._filled : self._filled + count] = pcm[cursor : cursor + count]
            cursor += count
            self._filled += count
            if self._filled == FRAME_SAMPLES:
                position = start + cursor - FRAME_SAMPLES
                if not self.input.push(self._capture, position, self._epoch):
                    self.capture_drops += 1
                self._filled = 0

    def _fade_to_silence(self, out, start, end):
        if self._playing and end > start:
            count = min(end - start, 64)
            np.multiply(self._fade_out[count], self._last, out=out[start : start + count])
            self._playing = False

    def _render_output(self, out, start):
        end = start + len(out)
        cursor = start
        played = 0
        ring = self.output
        out.fill(0)
        while ring.read < ring.written and cursor < end:
            index = ring.read % ring.capacity
            position = ring.positions[index]
            limit = position + FRAME_SAMPLES
            if limit <= cursor:
                ring.read += 1
                self.late_frames += 1
                continue
            if position >= end:
                break
            left = max(cursor, position)
            right = min(end, limit)
            self._fade_to_silence(out, cursor - start, left - start)
            chunk = out[left - start : right - start]
            chunk[:] = ring.pcm[index, left - position : right - position]
            if not self._playing:
                count = min(len(chunk), 64)
                chunk[:count] *= self._fade_in[count]
                self._playing = True
            self._last[0] = chunk[-1]
            played += right - left
            cursor = right
            if right == limit:
                ring.read += 1
        self._fade_to_silence(out, cursor - start, len(out))
        self.played_samples += played
        if self.first_output is not None:
            self.missed_samples += max(0, end - max(start, self.first_output) - played)

    def callback(self, indata, outdata, frames, _times, status):
        start = self.position
        self.position += frames
        if status:
            if status.input_overflow or status.input_underflow:
                self._epoch += 1
                self._filled = 0
                self.input_flags += 1
            if status.output_overflow or status.output_underflow:
                self.output_flags += 1
        self._capture_input(indata, start)
        self._render_output(outdata, start)


def playout_offset(driver_delay, alignment_ms, *, content_lead_frames):
    """Return a fixed playout lag on the shared callback sample clock."""
    target = content_lead_frames * FRAME_SAMPLES
    correction = round((alignment_ms / 1_000 - driver_delay) * SAMPLE_RATE)
    return max(3 * FRAME_SAMPLES, target + correction)
