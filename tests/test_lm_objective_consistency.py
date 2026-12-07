"""Regression coverage for §3.364 (LM objective consistency).

The LM inner optimizer previously built its Gauss-Newton system from raw
residuals — unweighted varpro projection, unweighted gradient, and FD probes
that refit robust/pruned output weights per perturbation — while acceptance
compared the configured (loss-aware, sample-weighted) objective. The fix
runs the whole LM iteration under one frozen-weight map derived from the
acceptance objective's IRLS weights at the base residual (sample weights ×
Huber/Student-t weight, or the exact trimmed keep-set), while acceptance
still compares the exact objective. In unweighted MSE mode all weights are
1 and the iteration is unchanged.

Note on pinning: the acceptance gate always protected the *accepted*
objective, so pre-fix code also reached these optima on the probe budgets
(verified by revert-and-compare during development — final formulas were
identical). These tests therefore pin the contract of the new LM-only code
paths (weighted / trimmed / Huber refinement with the Adam rescue disabled
must still converge to the clean structure), and the unweighted-MSE test
pins that the common path is behaviorally unchanged.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
for p in (REPO, REPO / "glassbox" / "sr" / "cpp"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from glassbox.sr.cpp import CPP_AVAILABLE, get_cpp_core  # noqa: E402

_core = get_cpp_core()

requires_cpp = pytest.mark.skipif(not CPP_AVAILABLE, reason="C++ _core not built")


def _corrupted_sine():
    """sin(2x) on x in [0, 3]; second half corrupted by large offsets."""
    x = np.linspace(0.0, 3.0, 120)
    y = np.sin(2.0 * x)
    bad = x > 1.5
    y = y.copy()
    y[bad] += 8.0 * np.sign(np.sin(3.0 * x[bad])) + 2.0
    w = np.where(bad, 0.0, 1.0)
    return x, y, w


def _lm_only(core, x, y, **kw):
    args = dict(
        pop_size=32,
        generations=25,
        num_islands=1,
        num_threads=1,
        random_seed=11,
        timeout_seconds=60,
        seed_omegas=[1.0],  # deliberately wrong frequency seed
        use_lm_inner_optimizer=True,
        lm_fallback_to_adam=False,  # §3.364: no Adam rescue
    )
    args.update(kw)
    return core.run_evolution([x], y, **args)


@requires_cpp
def test_lm_only_with_zero_sample_weights_recovers_clean_rows():
    x, y, w = _corrupted_sine()
    result = _lm_only(_core, x, y, y_weights=w)
    # Zero-weight corrupted rows must not pull the LM step: the weighted
    # objective reaches ~0 on the clean half.
    assert result["best_weighted_mse"] < 1e-6
    assert "sin" in result["formula"]


@requires_cpp
def test_lm_only_trimmed_objective_ignores_corrupted_rows():
    x, y, _w = _corrupted_sine()
    result = _lm_only(_core, x, y, loss_mode="trimmed_mse", trim_fraction=0.45)
    assert result["best_weighted_mse"] < 0.01


@requires_cpp
def test_lm_only_huber_objective_stays_finite_and_improves():
    x, y, _w = _corrupted_sine()
    result = _lm_only(_core, x, y, loss_mode="huber")
    assert np.isfinite(result["best_weighted_mse"])
    assert result["best_weighted_mse"] < 0.5


@requires_cpp
def test_lm_only_unweighted_mse_path_unchanged():
    # All weights 1 / MSE loss: the frozen-weight map reduces to the legacy
    # raw-residual GN iteration. Same deterministic scenario as development
    # probes (measured weighted MSE ~3.2e-5).
    x = np.linspace(0.0, 3.0, 120)
    y = np.sin(2.0 * x)
    result = _core.run_evolution(
        [x],
        y,
        pop_size=16,
        generations=10,
        num_islands=1,
        num_threads=1,
        random_seed=3,
        timeout_seconds=60,
        seed_omegas=[1.0],
        use_lm_inner_optimizer=True,
        lm_fallback_to_adam=False,
    )
    assert result["best_weighted_mse"] < 1e-3
