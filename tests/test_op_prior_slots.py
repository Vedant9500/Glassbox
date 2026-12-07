"""Regression coverage for §3.278/§3.279 (explicit unary-op prior slots).

§3.278: the wrapper used to sum the proposer's ``power`` and ``int_pow``
priors into one slot, and the native engine then re-split that slot with a
fixed legacy 75/25 Power/IntPow ratio — silently reinterpreting the
proposer's intended ratio whenever it differed from 75/25.

§3.279: Abs mass could not be expressed at all: the wrapper never sent an
Abs entry and the native side appended a hard 0.0 for the 6th slot.

The fix builds the full native 6-slot vector
[Periodic, Power, IntPow, Exp, Log, Abs] in the wrapper (honoring explicit
``int_pow``/``abs`` entries) while reproducing the legacy 75/25 split
bit-for-bit for payloads that carry no ``int_pow`` entry.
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
from glassbox.sr.sklearn_wrapper import _cpp_op_priors_from_proposer  # noqa: E402

_core = get_cpp_core()

requires_cpp = pytest.mark.skipif(not CPP_AVAILABLE, reason="C++ _core not built")


def test_legacy_payload_reproduces_75_25_split():
    # No "int_pow" key: historical behavior — power mass split 75/25 into
    # Power/IntPow by the native legacy expansion, Abs appended as 0.
    pp = {"periodic": 0.8, "power": 0.08, "exp": 0.02, "log": 0.05}
    assert _cpp_op_priors_from_proposer(pp) == pytest.approx(
        [0.8, 0.06, 0.02, 0.02, 0.05, 0.0]
    )


def test_explicit_int_pow_and_abs_are_honored():
    # A proposer that wants IntPow-heavy search (inverse of the legacy
    # 75/25 split) and some Abs mass must get exactly that distribution.
    pp = {
        "periodic": 0.5,
        "power": 0.01,
        "int_pow": 0.09,
        "exp": 0.02,
        "log": 0.05,
        "abs": 0.03,
    }
    assert _cpp_op_priors_from_proposer(pp) == pytest.approx(
        [0.5, 0.01, 0.09, 0.02, 0.05, 0.03]
    )


def test_explicit_zero_int_pow_is_honored_not_split():
    # "int_pow" present but zero means "no IntPow mass" — distinct from the
    # legacy absent-key case, which splits.
    pp = {"power": 0.08, "int_pow": 0.0}
    out = _cpp_op_priors_from_proposer(pp)
    assert out[1] == pytest.approx(0.08)
    assert out[2] == pytest.approx(0.0)


def test_defaults_match_previous_wrapper_defaults():
    assert _cpp_op_priors_from_proposer({}) == pytest.approx(
        [0.8, 0.06, 0.02, 0.02, 0.05, 0.0]
    )
    assert _cpp_op_priors_from_proposer(None) == pytest.approx(
        [0.8, 0.06, 0.02, 0.02, 0.05, 0.0]
    )


def test_partial_payload_fills_documented_defaults():
    out = _cpp_op_priors_from_proposer({"power": 0.2, "abs": 0.1})
    assert out == pytest.approx([0.8, 0.15, 0.05, 0.02, 0.05, 0.1])


@requires_cpp
def test_native_accepts_explicit_six_slot_priors_with_abs_mass():
    x = np.linspace(0.0, 1.0, 60)
    y = np.abs(x - 0.5) + 0.05 * x
    result = _core.run_evolution(
        [x],
        y,
        pop_size=16,
        generations=3,
        num_islands=1,
        num_threads=1,
        random_seed=7,
        timeout_seconds=30,
        # Periodic, Power, IntPow, Exp, Log, Abs — Abs-heavy on purpose.
        op_priors=[0.1, 0.1, 0.1, 0.1, 0.1, 0.5],
    )
    assert result["formula"]


@requires_cpp
def test_native_still_accepts_legacy_four_slot_priors():
    x = np.linspace(0.0, 1.0, 60)
    y = np.sin(2.0 * x)
    result = _core.run_evolution(
        [x],
        y,
        pop_size=16,
        generations=3,
        num_islands=1,
        num_threads=1,
        random_seed=7,
        timeout_seconds=30,
        # Legacy [Periodic, Power, Exp, Log] form.
        op_priors=[0.8, 0.08, 0.02, 0.05],
    )
    assert result["formula"]
