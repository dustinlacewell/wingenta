import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import sounddevice as sd

from wingenta._duplex import DuplexBridge, FrameRing, playout_offset
from wingenta.calibration import detect_delay
from wingenta.inference import FRAME_SAMPLES, Controls, PreparedControls
from wingenta.live import AudioDeviceError, LiveMix, MicGate, _console_steering, _run_stream, _steer, open_live_stream


def block(bridge, pcm):
    pcm = np.asarray(pcm, dtype=np.float32).reshape(-1, 1)
    out = np.empty((len(pcm), 2), dtype=np.float32)
    bridge.callback(pcm, out, len(pcm), None, None)
    return out


class LiveTests(unittest.TestCase):
    def test_readiness_gate_captures_input_while_playback_waits(self):
        bridge = DuplexBridge()
        captured, generated, output = [], [], []
        pcm = np.full(FRAME_SAMPLES, 0.1, dtype=np.float32)

        class Stream:
            latency = (0.02, 0.03)

            @property
            def active(self):
                output.append(block(bridge, pcm))
                return True

        def process(frame):
            generated.append(len(captured))
            return frame.copy()

        session = SimpleNamespace(process=process, reset=Mock(), frame_seconds=[])
        _run_stream(Stream(), bridge, session, mix=LiveMix(gate_db=-120), ready=lambda: len(captured) >= 6,
                    on_input=lambda samples: captured.append(samples[0]), stopping=lambda: len(output) == 18,
                    log=lambda *args, **kwargs: None)
        self.assertEqual(len(captured), 17)
        self.assertEqual(generated, list(range(6, 18)))
        self.assertFalse(np.any(output[:7]))
        self.assertTrue(np.any(output[-1]))
        self.assertEqual(bridge.missed_samples, 0)

    def test_recovery_keeps_queued_frames_with_playout_time_left(self):
        ring = FrameRing(8, 1)
        pcm = np.zeros((FRAME_SAMPLES, 1), dtype=np.float32)
        for index in range(4):
            self.assertTrue(ring.push(pcm, index * FRAME_SAMPLES))
        offset = playout_offset(0.054, 0, content_lead_frames=6)
        cutoff = 5 * FRAME_SAMPLES - offset
        self.assertEqual(ring.discard_before(cutoff), 1)
        self.assertEqual(ring.take(pcm), (FRAME_SAMPLES, 0))
        self.assertEqual(ring.discard_before(10 * FRAME_SAMPLES), 1)
        self.assertEqual(ring.take(pcm), (3 * FRAME_SAMPLES, 0))
        self.assertEqual(ring.discard_before(10 * FRAME_SAMPLES), 0)

    def test_duplex_open_error_names_the_blocked_output(self):
        blocked = sd.PortAudioError("Invalid device", -9996)
        with (patch.object(sd, "WasapiSettings"), patch.object(sd, "Stream", side_effect=blocked),
              patch.object(sd, "OutputStream", side_effect=blocked)):
            with self.assertRaisesRegex(AudioDeviceError, "output Headphones.*exclusive use") as error:
                with open_live_stream((1, "Mic"), (2, "Headphones"), start=False):
                    self.fail("The rejected stream was yielded")
            self.assertEqual(error.exception.direction, "output")

    def test_stopped_stream_is_closed_if_model_startup_is_cancelled(self):
        with patch.object(sd, "WasapiSettings"), patch.object(sd, "Stream") as factory:
            with open_live_stream((1, "Mic"), (2, "Headphones"), start=False) as (stream, _):
                stream.start.assert_not_called()
            factory.return_value.close.assert_called_once()

    def test_console_adjusts_the_running_session_without_replacing_style(self):
        prepared = PreparedControls(Controls(prompt="piano", cfg_audio=1.2, coherence=0.95), (1, 2))
        session = Mock()
        keys = iter(("]", "-", "\x00", "]"))
        console = SimpleNamespace(kbhit=lambda: True, getwch=lambda: next(keys))
        with patch.dict("sys.modules", {"msvcrt": console}), patch("sys.stdin.isatty", return_value=True):
            poll = _console_steering(session, prepared)
            for _ in range(3):
                poll()
        self.assertEqual(session.set_controls.call_count, 2)
        result = session.set_controls.call_args.args[0]
        self.assertEqual(result.style, prepared.style)
        self.assertEqual(result.controls.prompt, "piano")
        self.assertEqual(result.controls.cfg_audio, 1.3)
        self.assertEqual(result.controls.coherence, 0.94)
        unchanged = Controls(cfg_audio=2, coherence=1)
        self.assertEqual(_steer(_steer(unchanged, "]"), "+"), unchanged)

    def test_mic_gate_skips_idle_audio_and_stays_open_for_a_breath(self):
        gate = MicGate(-48)
        self.assertFalse(gate.observe(-60))
        self.assertFalse(gate.observe(-40))
        self.assertFalse(gate.observe(-60))
        self.assertFalse(gate.observe(-40))
        self.assertTrue(gate.observe(-40))
        for _ in range(50):  # A two-second breath stays inside the default hold.
            self.assertTrue(gate.observe(-60))
        self.assertTrue(gate.observe(-40))
        for _ in range(74):
            self.assertTrue(gate.observe(-60))
        self.assertFalse(gate.observe(-60))
        self.assertFalse(gate.observe(-42))
        self.assertTrue(gate.observe(-42))

    def test_mic_gate_uses_a_custom_hold(self):
        gate = MicGate(-48, hold_seconds=1.25)
        self.assertFalse(gate.observe(-40))
        self.assertTrue(gate.observe(-40))
        for _ in range(31):
            self.assertTrue(gate.observe(-60))
        self.assertFalse(gate.observe(-60))

    def test_mic_gate_can_run_continuously(self):
        gate = MicGate(-120)
        self.assertTrue(gate.active)
        self.assertTrue(gate.observe(-120))

    def test_capture_joins_uneven_blocks_and_keeps_absolute_positions(self):
        bridge = DuplexBridge()
        pcm = np.arange(2 * FRAME_SAMPLES, dtype=np.float32)
        for start in range(0, len(pcm), 517):
            block(bridge, pcm[start : start + 517])
        storage = np.empty((FRAME_SAMPLES, 1), dtype=np.float32)
        for start in (0, FRAME_SAMPLES):
            self.assertEqual(bridge.input.take(storage), (start, 0))
            np.testing.assert_array_equal(storage[:, 0], pcm[start : start + FRAME_SAMPLES])
        self.assertIsNone(bridge.input.take(storage))

    def test_full_capture_ring_rejects_one_frame_without_overwriting(self):
        bridge = DuplexBridge()
        for n in range(9):
            block(bridge, np.full(FRAME_SAMPLES, n, dtype=np.float32))
        self.assertEqual(bridge.capture_drops, 1)
        storage = np.empty((FRAME_SAMPLES, 1), dtype=np.float32)
        for n in range(8):
            self.assertEqual(bridge.input.take(storage), (n * FRAME_SAMPLES, 0))
            self.assertTrue((storage == n).all())
        block(bridge, np.ones(FRAME_SAMPLES))
        self.assertEqual(bridge.input.take(storage), (9 * FRAME_SAMPLES, 0))

    def test_playout_preserves_sample_positions_through_a_gap(self):
        bridge = DuplexBridge()
        frame = np.ones((FRAME_SAMPLES, 2), dtype=np.float32)
        bridge.queue_output(frame, 200)
        first = block(bridge, np.zeros(700))
        self.assertFalse(first[:200].any())
        self.assertTrue((first[264:] == 1).all())
        second = block(bridge, np.zeros(1_600))
        self.assertTrue((second[:1_420] == 1).all())
        self.assertAlmostEqual(float(second[1_420, 0]), 1)
        self.assertAlmostEqual(float(second[1_483, 0]), 0)
        self.assertFalse(second[1_484:].any())
        self.assertEqual(bridge.missed_samples, 180)
        bridge.queue_output(frame, 500)
        bridge.queue_output(frame, 2_600)
        third = block(bridge, np.zeros(700))
        self.assertEqual(bridge.late_frames, 0)
        self.assertTrue((third[364:] == 1).all())

    def test_expired_frame_and_alignment_bounds(self):
        bridge = DuplexBridge()
        block(bridge, np.zeros(2_000))
        bridge.queue_output(np.ones((FRAME_SAMPLES, 2), dtype=np.float32), 0)
        self.assertFalse(block(bridge, np.zeros(300)).any())
        self.assertEqual(bridge.late_frames, 1)
        self.assertEqual(playout_offset(0.054, 0, content_lead_frames=6), 8_928)
        self.assertEqual(playout_offset(0.054, -150, content_lead_frames=6), 3 * FRAME_SAMPLES)

    def test_loopback_detection_finds_an_inverted_probe_and_rejects_silence(self):
        rng = np.random.default_rng(0)
        probe = rng.normal(0, 0.1, 300).astype(np.float32)
        samples = rng.normal(0, 0.001, 1_200).astype(np.float32)
        samples[156 : 156 + len(probe)] -= 0.2 * probe
        self.assertEqual(detect_delay(samples, probe, 100, 500), 56)
        self.assertIsNone(detect_delay(np.zeros_like(samples), probe, 100, 500))
