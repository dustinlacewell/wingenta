"""Compare Wingenta's FP32 language model against Google's forced-token fixtures."""

import argparse
from pathlib import Path

import numpy as np
import torch

from wingenta.inference import _load_community


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", type=Path)
    parser.add_argument("community", type=Path)
    parser.add_argument("fixtures", type=Path, help="Output of Google's generate_test_reference_a2a.py")
    args = parser.parse_args()

    _load_community(args.community)
    from mrt3_torch.mrt3 import build_conditioning
    from wingenta._community import load_models

    torch.set_float32_matmul_precision("highest")
    checkpoint = args.assets / "checkpoints" / "mrt3_base.safetensors"
    encoder = args.assets / "resources" / "spectrostream" / "encoder.safetensors"
    model, *_ = load_models(checkpoint, encoder, dtype=torch.float32)
    cfg = model.cfg
    # Decoded conditioning IDs from Google's A2A reference generator.
    style = [660, 697, 803, 530, 422, 702] + [-1] * 6
    audio = [681, 886, 404, 457, 991, 119, 1023, 35]
    cond = build_conditioning(cfg, style, audio, None, 2.0, 0.1, 2.0)
    cond = torch.tensor(cond, device="cuda").reshape(1, 1, -1)
    state = model.init_state(1, "cuda", torch.float32)
    temperature = torch.tensor([1.3], device="cuda")
    top_k = torch.tensor([40], device="cuda")
    alpha = torch.tensor([cfg.temporal_dropout_alpha], device="cuda")

    with torch.no_grad():
        for index in range(1, 4):
            prefix = args.fixtures / f"jax_fp32_step{index}"
            samples = np.load(f"{prefix}_depth_samples.npy").reshape(1, cfg.num_codebooks)
            forced = torch.as_tensor(samples, device="cuda", dtype=torch.long)
            tokens, state, temporal, logits = model.step(
                cond, state, temperature, top_k, alpha, forced=forced, return_debug=True,
            )
            np.testing.assert_array_equal(tokens.cpu().numpy().reshape(samples.shape), samples)

            expected_temporal = np.load(f"{prefix}_temporal_outputs.npy")
            raw_logits = np.load(f"{prefix}_depth_logits.npy").reshape(cfg.num_codebooks, -1)
            cap = cfg.soft_cap_logits
            expected_logits = np.tanh(raw_logits / cap) * cap
            temporal = temporal.cpu().numpy()
            logits = logits[0].cpu().numpy()
            print(f"Step {index}: temporal max error {np.max(np.abs(temporal - expected_temporal)):.6g}, "
                  f"logit max error {np.max(np.abs(logits - expected_logits)):.6g}", flush=True)
            np.testing.assert_allclose(temporal, expected_temporal, atol=1e-3, rtol=0)
            np.testing.assert_allclose(logits, expected_logits, atol=1e-3, rtol=0)


if __name__ == "__main__":
    main()
