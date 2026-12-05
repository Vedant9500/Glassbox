"""Regression coverage for PERF_ACCURACY_CHANGES batch 4 (remaining B1 opens).

Batch 4 closes the three substantive B1 items that were still open:

* §3.348 — protected Division keeps the C++ forward value but gets a
  straight-through sign so the right child carries gradient at ``y=0``.
* §3.354 — direct-evaluation helpers (``refine_constants``,
  ``refine_inner_params``, ``cleanup_graph``) bind the engine's arithmetic
  temperature instead of inheriting another engine's process default.
* §3.356 — the Simple-policy scratch arena is depth-indexed per thread, so a
  nested evaluation cannot overwrite an outer frame's column views.

§3.348 is pinned directly (forward parity + nonzero gradient at the
singularity). §3.354 and §3.356 are latent/race hazards, so the tests pin the
observable invariants they must preserve: results are reproducible across
intervening engines with a different temperature, and repeated evaluations of
different sample counts stay deterministic.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from glassbox.sr.cpp import CPP_AVAILABLE, get_cpp_core

pytestmark = pytest.mark.skipif(not CPP_AVAILABLE, reason="C++ _core not built")


# ── §3.348: straight-through protected-division sign ─────────────────────


def _division_graph():
    from glassbox.sr.cpp.export_pytorch import CppGraphModule

    return CppGraphModule(
        {
            "nodes": [
                {"type": CppGraphModule.TYPE_INPUT, "feature_idx": 0},
                {"type": CppGraphModule.TYPE_INPUT, "feature_idx": 1},
                {
                    "type": CppGraphModule.TYPE_BINARY,
                    "left_child": 0,
                    "right_child": 1,
                    "binary_op": CppGraphModule.BINARY_DIVISION,
                    "beta": 0.0,
                    "gamma": 0.0,
                    "tau": 0.0,
                },
            ],
            # Keep only the division root active (the other two weights are
            # below the kOutputWeightActive gate).
            "output_weights": [0.0, 0.0, 1.0],
            "output_bias": 0.0,
            "formula": "x0*sign(x1)/(abs(x1)+1e-6)",
        }
    )


def test_s348_forward_matches_native_protected_division():
    module = _division_graph()
    x = torch.tensor(
        [[0.7, -1.3], [-0.4, 2.0], [1.1, 0.25]], dtype=torch.float64
    )
    out, _ = module(x)
    expected = x[:, 0] * torch.sign(x[:, 1]) / (torch.abs(x[:, 1]) + 1e-6)
    assert torch.allclose(out, expected, rtol=0.0, atol=0.0)


def test_s348_right_child_gradient_is_nonzero_at_zero_divisor():
    module = _division_graph()
    x0 = 1.0
    x1 = 0.0
    x = torch.tensor([[x0, x1]], dtype=torch.float64, requires_grad=True)

    out, _ = module(x)
    # Forward is unchanged: sign(0) == 0, so the protected division is 0.
    assert float(out.item()) == 0.0

    out.sum().backward()
    grad_x1 = float(x.grad[0, 1])
    # d/dy [x0 * sign(y) / (|y| + eps)] at y=0: abs' and the true sign'
    # are both 0, so the old port returned 0. The straight-through sign adds
    # x0/eps.
    assert grad_x1 == pytest.approx(x0 / 1e-6, rel=1e-12)

    # The left child keeps its ordinary gradient.
    assert float(x.grad[0, 0]) == pytest.approx(0.0, abs=0.0)


def test_s348_straight_through_sign_unit_contract():
    from glassbox.sr.cpp.export_pytorch import _StraightThroughSign

    y = torch.tensor([-2.0, -0.0, 0.0, 3.0], dtype=torch.float64, requires_grad=True)
    s = _StraightThroughSign.apply(y)
    assert torch.equal(s, torch.sign(y))
    s.sum().backward()
    assert torch.equal(y.grad, torch.ones_like(y))


# ── §3.354 / §3.356: native evaluation invariants ────────────────────────


def _small_run(core, *, seed: int, temperature: float, generations: int = 1):
    x = np.linspace(-2.0, 2.0, 48)
    y = np.sin(2.0 * x) + 0.3 * x**2
    return core.run_evolution(
        [x],
        y,
        pop_size=24,
        generations=generations,
        num_islands=2,
        num_threads=2,
        random_seed=seed,
        timeout_seconds=60,
        arithmetic_temperature=temperature,
        allowed_binary_ops=[0],  # Arithmetic gates: temperature-sensitive
    )


def _publish_temperature(core, temperature: float):
    """Run a small single-pop engine to publish a process-default temperature."""
    x = np.linspace(-2.0, 2.0, 32)
    y = np.sin(x)
    return core.run_evolution(
        [x],
        y,
        pop_size=8,
        generations=1,
        num_islands=1,
        num_threads=1,
        random_seed=1,
        timeout_seconds=30,
        arithmetic_temperature=temperature,
    )


def test_s354_configured_temperature_survives_intervening_engine():
    """A different engine's process default must not leak into this run."""
    core = get_cpp_core()

    try:
        _publish_temperature(core, 0.5)
        first = _small_run(core, seed=1234, temperature=100.0)

        _publish_temperature(core, 50.0)
        second = _small_run(core, seed=1234, temperature=100.0)

        assert float(second["best_mse"]) == float(first["best_mse"])
        assert second["formula"] == first["formula"]
        assert float(second["effective_arithmetic_temperature"]) == pytest.approx(100.0)
    finally:
        # The native engine publishes its temperature as a process default.
        # Restore the historical default so later tests that assume 5.0 (e.g.
        # the seed-dedupe reference math) are not order-dependent.
        _publish_temperature(core, 5.0)


def test_s356_arena_reuse_is_deterministic_across_sample_counts():
    """Different sample counts reuse the same thread-local arena slot cleanly."""
    core = get_cpp_core()
    x = np.linspace(-2.0, 2.0, 40)
    y = np.sin(x) + 0.25 * x

    def run(n: int):
        return core.run_evolution(
            [x[:n]],
            y[:n],
            pop_size=16,
            generations=1,
            num_islands=1,
            num_threads=1,
            random_seed=909,
            timeout_seconds=30,
        )

    run(40)
    small_a = run(24)
    run(40)
    small_b = run(24)

    assert float(small_a["best_mse"]) == float(small_b["best_mse"])
    assert small_a["formula"] == small_b["formula"]


def test_s356_concurrent_engines_do_not_share_scratch():
    """Thread-local arenas keep concurrent engines independent."""
    import threading

    core = get_cpp_core()
    x = np.linspace(-2.0, 2.0, 48)
    y = np.sin(3.0 * x) + 0.1 * x

    def run(seed: int):
        return core.run_evolution(
            [x],
            y,
            pop_size=20,
            generations=2,
            num_islands=2,
            num_threads=1,
            random_seed=seed,
            timeout_seconds=60,
        )

    reference = {seed: run(seed) for seed in (11, 22)}
    results: dict[int, dict] = {}
    lock = threading.Lock()

    def worker(seed: int):
        out = run(seed)
        with lock:
            results[seed] = out

    threads = [threading.Thread(target=worker, args=(seed,)) for seed in (11, 22)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    for seed in (11, 22):
        assert float(results[seed]["best_mse"]) == float(reference[seed]["best_mse"])
        assert results[seed]["formula"] == reference[seed]["formula"]
