"""Regression coverage for the §3.429 shape-validation hardening.

A third-party review of ``core.cpp`` flagged missing rank/length checks in the
refinement and noise-reduction FFI wrappers. Two turned out to be real:

* ``refine_frequencies`` / ``refine_powers`` / ``refine_periodic_rational``
  built an ``n = x.size()`` design matrix and solved it against ``y``. An
  ``x``/``y`` length mismatch drove the QR solve out of bounds and **aborted
  the interpreter** (SIGABRT), and 2D inputs were silently flattened.
* ``reduce_formula_noise`` mapped each ``X`` entry purely by size, so a
  short/long feature silently returned a degenerate reduction instead of an
  error (inconsistent with ``eval_formula_exact``'s §3.313/§3.314 contract).

These tests pin the reject contract and confirm well-formed inputs still pass.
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


def _xy(n=50):
    x = np.linspace(0.0, 1.0, n)
    y = 2.0 * x + 0.1 * np.sin(x)
    return x, y


@requires_cpp
@pytest.mark.parametrize(
    "call",
    [
        lambda x, y: _core.refine_frequencies(x, y, [1.0], steps=2),
        lambda x, y: _core.refine_powers(x, y, [1.5], [], steps=2),
        lambda x, y: _core.refine_periodic_rational(x, y, 1.0, 1.0, steps=2),
    ],
    ids=["frequencies", "powers", "periodic_rational"],
)
def test_refine_rejects_mismatched_x_y_length(call):
    x, y = _xy()
    with pytest.raises(ValueError):
        call(x, y[:-10])


@requires_cpp
@pytest.mark.parametrize(
    "call",
    [
        lambda x, y: _core.refine_frequencies(x, y, [1.0], steps=2),
        lambda x, y: _core.refine_powers(x, y, [1.5], [], steps=2),
        lambda x, y: _core.refine_periodic_rational(x, y, 1.0, 1.0, steps=2),
    ],
    ids=["frequencies", "powers", "periodic_rational"],
)
def test_refine_rejects_2d_x(call):
    x, y = _xy()
    with pytest.raises(ValueError):
        call(x.reshape(5, 10), y)


@requires_cpp
def test_refine_rejects_empty_input():
    with pytest.raises(ValueError):
        _core.refine_frequencies(np.array([]), np.array([]), [1.0], steps=2)


@requires_cpp
def test_refine_accepts_matching_inputs():
    x, y = _xy()
    omegas, mse = _core.refine_frequencies(x, y, [1.0], steps=5)
    assert np.isfinite(mse)
    assert len(omegas) == 1


@requires_cpp
@pytest.mark.parametrize(
    "bad_x",
    [
        np.linspace(0.0, 1.0, 10),  # too short
        np.linspace(0.0, 1.0, 90),  # too long
    ],
    ids=["short", "long"],
)
def test_reduce_noise_rejects_x_length_mismatch(bad_x):
    x, y = _xy()
    with pytest.raises(ValueError):
        _core.reduce_formula_noise("2*x0", [bad_x], y)


@requires_cpp
def test_reduce_noise_rejects_2d_x_entry():
    x, y = _xy()
    with pytest.raises(ValueError):
        _core.reduce_formula_noise("2*x0", [x.reshape(5, 10)], y)


@requires_cpp
def test_reduce_noise_rejects_2d_y():
    x, y = _xy()
    with pytest.raises(ValueError):
        _core.reduce_formula_noise("2*x0", [x], y.reshape(5, 10))


@requires_cpp
def test_reduce_noise_accepts_matching_inputs():
    x, y = _xy()
    out = _core.reduce_formula_noise("2*x0", [x], y)
    assert out == "2*x"
