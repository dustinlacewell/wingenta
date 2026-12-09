"""Real-weight CUDA regression checks using the pinned M0 WAV fixture."""

import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

from wingenta.inference import Controls, FRAME_SAMPLES, InferenceWorker, LATENCY_FRAMES

ENV = ("WINGENTA_ASSETS", "WINGENTA_COMMUNITY", "WINGENTA_TEST_AUDIO")


@unittest.skipUnless(all(os.environ.get(key) for key in ENV), "MRT3 assets, checkout and WAV are required")
class NativeInferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.assets, checkout, fixture = (Path(os.environ[key]) for key in ENV)
        cls.worker = InferenceWorker(cls.assets, checkout)
        cls.samples, rate = sf.read(fixture, dtype="float32", always_2d=True)
        assert rate == 48_000 and cls.samples.shape[1] == 2
        assert len(cls.samples) >= 64 * FRAME_SAMPLES

    def test_incremental_encoder_matches_full_track(self):
        import torch
        from mrt3_torch.spectrostream_encoder import load_spectrostream_encoder, rvq_encode
        from safetensors import safe_open
        from wingenta._encoder import StreamingEncoder

        weights = self.assets / "resources" / "spectrostream" / "encoder.safetensors"
        batch = load_spectrostream_encoder(weights).eval().cuda()
        checkpoint = self.assets / "checkpoints" / "mrt3_base.safetensors"
        with safe_open(checkpoint, framework="pt", backend="pread") as source:
            quantizer = source.get_tensor("params/soundstream/quantizer/embedding").cuda()
        encoder = StreamingEncoder(batch, "cuda")
        frames = len(self.samples) // FRAME_SAMPLES
        pcm = torch.from_numpy(self.samples[: frames * FRAME_SAMPLES]).cuda()
        with torch.no_grad(), torch.backends.cudnn.flags(allow_tf32=False):
            reference = batch.forward_features(pcm[None])[:, : frames - 1]
            chunks = [encoder.step(frame) for frame in pcm.split(FRAME_SAMPLES)]
            self.assertIsNone(chunks[0])
            actual = torch.cat(chunks[1:], dim=1)
            torch.testing.assert_close(actual, reference, rtol=1e-4, atol=2e-5)
            self.assertTrue(torch.equal(rvq_encode(actual, quantizer, 8), rvq_encode(reference, quantizer, 8)))

            duplicated_mono = pcm[: 25 * FRAME_SAMPLES, :1].repeat(1, 2)
            blocks = duplicated_mono.split(FRAME_SAMPLES)
            mono_encoder = StreamingEncoder(batch, "cuda", mono_input=True)
            encoder.reset()
            stereo_groups = [encoder.step(block) for block in blocks][1:]
            mono_groups = [mono_encoder.step(block) for block in blocks][1:]
            unoptimized = torch.cat(stereo_groups, dim=1)
            optimized = torch.cat(mono_groups, dim=1)
            torch.testing.assert_close(optimized, unoptimized, rtol=1e-4, atol=2e-5)
            self.assertTrue(torch.equal(rvq_encode(optimized, quantizer, 8), rvq_encode(unoptimized, quantizer, 8)))

    def test_chunk_boundaries_controls_and_session_rng(self):
        initial = self.worker.prepare_controls(Controls(prompt="warm upright bass", role="bass"))
        changed = self.worker.prepare_controls(Controls(prompt="warm upright bass", role="drums"))
        first = self.worker.start_session(initial, seed=41)
        second = self.worker.start_session(initial, seed=41)
        split = (len(self.samples) // FRAME_SAMPLES // 2) * FRAME_SAMPLES
        samples = self.samples[:-137]

        first_prefix = first.process(samples[:split])
        first.set_controls(changed)
        first_output = np.concatenate((first_prefix, first.process(samples[split:]), first.finish()))

        irregular = [second.process(samples[i : min(i + 4873, split)]) for i in range(0, split, 4873)]
        second.set_controls(changed)
        for i in range(split, len(samples), 1081):
            irregular.append(second.process(samples[i : i + 1081]))
        irregular.append(second.finish())
        self.assertEqual(first_output.shape, (len(samples) + LATENCY_FRAMES * FRAME_SAMPLES, 2))
        np.testing.assert_array_equal(first_output, np.concatenate(irregular))
        self.assertGreater(float(np.max(np.abs(first_output))), 0.0)
        with self.assertRaises(RuntimeError):
            second.process(samples[:FRAME_SAMPLES])

        second.reset()
        second.set_controls(initial)
        unchanged = np.concatenate((second.process(samples), second.finish()))
        np.testing.assert_array_equal(unchanged[:split], first_prefix)
        self.assertFalse(np.array_equal(first_output[split:], unchanged[split:]))

    def test_live_codec_graph_matches_eager_codec_after_reset(self):
        controls = self.worker.prepare_controls(Controls(role="other", cfg_audio=1.2))
        samples = np.repeat(self.samples[: 45 * FRAME_SAMPLES, :1], 2, axis=1)
        with patch.object(self.worker._engine_type, "_capture_codecs"):
            reference = self.worker.start_session(controls, seed=41, mono_input=True)
        captured = self.worker.start_session(controls, seed=41, mono_input=True)
        self.assertIsNotNone(captured._engine._encoder_graph)
        self.assertIsNotNone(captured._engine._decoder_graph)

        expected = np.concatenate((reference.process(samples), reference.finish()))
        for _ in range(2):
            actual = np.concatenate((captured.process(samples), captured.finish()))
            np.testing.assert_array_equal(actual, expected)
            captured.reset()

    def test_style_and_audio_conditioning_change_the_render(self):
        piano = self.worker.prepare_controls(Controls(prompt="soft sparse jazz piano", role="other", cfg_audio=1.2))
        guitar = self.worker.prepare_controls(Controls(prompt="fingerpicked nylon guitar", role="other", cfg_audio=1.2))
        self.assertNotEqual(piano.style, guitar.style)
        session = self.worker.start_session(piano, seed=41)
        samples = self.samples[:18 * FRAME_SAMPLES]
        piano_render = session.process(samples)
        session.reset()
        session.set_controls(guitar)
        guitar_render = session.process(samples)
        self.assertFalse(np.array_equal(piano_render, guitar_render))

        session.reset()
        session.set_controls(piano)
        quiet_render = session.process(np.zeros_like(samples))
        self.assertFalse(np.array_equal(piano_render, quiet_render))

    def test_coherence_updates_the_captured_model_midstream(self):
        before = self.worker.prepare_controls(Controls(coherence=1.0))
        after = self.worker.prepare_controls(Controls(coherence=0.95))
        session = self.worker.start_session(before, seed=41)
        midpoint = 12 * FRAME_SAMPLES
        session.process(self.samples[:midpoint])
        session.set_controls(after)
        session.process(self.samples[midpoint:midpoint + FRAME_SAMPLES])
        self.assertAlmostEqual(session._engine.s_alpha.item(), 0.95)
        self.assertEqual(session._engine.frames_in, 13)
