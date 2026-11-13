"""Confidence calibration and abstention for Urdu OCR.

A 2B-VLM decoding Nastaliq lines is *not* well calibrated: softmax probabilities
are systematically over-confident on dense ligatures and on noisy scans, so a raw
``0.97`` may mean "almost certainly right" on a clean print sample and "coin
flip" on a photograph. Any downstream system that thresholds confidence to route
a page to human review needs that number to mean something.

This module fits a scalar map from the model's own score (mean token
probability) to an empirical correctness probability, and turns it into an
abstention decision:

``identity``      no calibration, useful as an ablation and as the default
                  before any labelled data exists.
``temperature``   one parameter, ``sigmoid(logit(p) / T)``; fixes global
                  over/under-confidence without changing the ranking of
                  examples. Fitted by minimizing binary log-loss.
``isotonic``      monotone step/piecewise-linear map fitted with
                  pool-adjacent-violators; strictly more expressive than
                  temperature scaling, but needs more data so it can overfit a
                  few hundred examples (keep a held-out split).

Design rules
------------
1. **stdlib only** (``math`` + ``dataclasses``). Calibration has to run inside the
   MCP server, on a GPU worker between eval passes, and in tests, without numpy
   or scikit-learn on the box.
2. **Deterministic.** No RNG, no set iteration order, fixed grids. Fitting twice
   on the same data yields bit-identical parameters, so a stored calibrator is
   reproducible.
3. **Never silently extrapolate.** With no fitted evidence a calibrator degrades
   to identity, and isotonic output is clamped to the fitted range instead of
   inventing values outside it.

Everything takes aligned sequences: ``confidences[i]`` is the model score for
example *i* and ``correct[i]`` is whether that example's transcription was
actually right (1.0/0.0, or any bool-like).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

__all__ = [
    "expected_calibration_error",
    "fit_temperature",
    "temperature_scale",
    "logit",
    "sigmoid",
    "binary_log_loss",
    "fit_isotonic",
    "apply_isotonic",
    "Calibrator",
    "CalibrationMethod",
    "EPS",
]

CalibrationMethod = Literal["temperature", "isotonic", "identity"]

# Probabilities are clipped away from 0/1 before taking a logit. 1e-6 keeps
# logit magnitude finite (|logit| <= ~13.8) without distorting real scores.
EPS = 1e-6

# Search range for temperature. Below ~0.05 the map is a step function; above
# ~20 it is a constant 0.5, so both extremes are degenerate and useless.
_MIN_TEMPERATURE = 0.05
_MAX_TEMPERATURE = 20.0
_GRID_POINTS = 120
_REFINE_ROUNDS = 4


# --------------------------------------------------------------------------
# Scalar helpers
# --------------------------------------------------------------------------

def _clip(value: float, lo: float = EPS, hi: float = 1.0 - EPS) -> float:
    """Clamp to ``[lo, hi]``; also maps NaN to the middle of the range."""
    if value != value:  # NaN
        return 0.5
    return lo if value < lo else hi if value > hi else value


def logit(probability: float) -> float:
    """``log(p / (1 - p))`` with *probability* clipped to ``(0, 1)``."""
    p = _clip(probability)
    return math.log(p / (1.0 - p))


def sigmoid(x: float) -> float:
    """Numerically stable logistic function."""
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    exp_x = math.exp(x)
    return exp_x / (1.0 + exp_x)


def _as_floats(confidences: Sequence[float]) -> list[float]:
    return [float(c) for c in confidences]


def _as_outcomes(correct: Sequence[float]) -> list[float]:
    """Coerce bools/ints/floats to 0.0/1.0 so Brier-style math is well defined."""
    return [1.0 if float(c) >= 0.5 else 0.0 for c in correct]


def _check_aligned(confidences: Sequence[float], correct: Sequence[float]) -> None:
    if len(confidences) != len(correct):
        raise ValueError(
            f"confidences ({len(confidences)}) and correct ({len(correct)}) "
            "must have the same length")
    if not confidences:
        raise ValueError("cannot fit or score a calibrator on an empty sample")


# --------------------------------------------------------------------------
# Calibration error
# --------------------------------------------------------------------------

def expected_calibration_error(
    confidences: Sequence[float],
    correct: Sequence[float],
    n_bins: int = 10,
) -> float:
    """Expected Calibration Error: weighted mean ``|accuracy - confidence|``.

    Equal-width bins over ``[0, 1]`` (the standard definition), weighted by bin
    population so a single lucky example cannot dominate. 0.0 is perfect; a
    score of 0.2 means "on average this model's confidence is 20 points away
    from its accuracy in the bins it actually uses", which for OCR is the
    difference between trusting a page and re-reading it.
    """
    _check_aligned(confidences, correct)
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")

    confs = _as_floats(confidences)
    outcomes = _as_outcomes(correct)
    total = len(confs)

    bin_conf = [0.0] * n_bins
    bin_hit = [0.0] * n_bins
    bin_count = [0] * n_bins
    for conf, hit in zip(confs, outcomes, strict=True):
        index = int(_clip(conf, 0.0, 1.0) * n_bins)
        if index >= n_bins:  # confidence exactly 1.0 lands in the last bin
            index = n_bins - 1
        bin_conf[index] += conf
        bin_hit[index] += hit
        bin_count[index] += 1

    ece = 0.0
    for count, conf_sum, hit_sum in zip(bin_count, bin_conf, bin_hit, strict=True):
        if not count:
            continue
        gap = abs(hit_sum / count - conf_sum / count)
        ece += (count / total) * gap
    return ece


def binary_log_loss(confidences: Sequence[float], correct: Sequence[float]) -> float:
    """Mean negative log-likelihood of the observed outcomes under *confidences*.

    Exposed because it is the objective temperature scaling minimizes: a
    calibration report that only prints ECE cannot show whether the fix helped.
    """
    _check_aligned(confidences, correct)
    confs = _as_floats(confidences)
    outcomes = _as_outcomes(correct)
    total = 0.0
    for conf, hit in zip(confs, outcomes, strict=True):
        p = _clip(conf)
        total -= math.log(p) if hit >= 0.5 else math.log(1.0 - p)
    return total / len(confs)


# --------------------------------------------------------------------------
# Temperature scaling
# --------------------------------------------------------------------------

def temperature_scale(conf: float, temperature: float) -> float:
    """Apply ``sigmoid(logit(conf) / temperature)``.

    ``T > 1`` softens an over-confident model; ``T < 1`` sharpens an
    under-confident one; ``T = 1`` is the identity.
    """
    if temperature <= 0.0 or not math.isfinite(temperature):
        return _clip(conf)
    return _clip(sigmoid(logit(conf) / temperature), 0.0, 1.0)


def _mean_log_loss_at(confs: list[float], outcomes: list[float], temperature: float) -> float:
    total = 0.0
    for conf, hit in zip(confs, outcomes, strict=True):
        p = _clip(sigmoid(logit(conf) / temperature))
        total -= math.log(p) if hit >= 0.5 else math.log(1.0 - p)
    return total / len(confs)


def _temperature_grid() -> list[float]:
    """Geometric grid from ``_MIN_TEMPERATURE`` to ``_MAX_TEMPERATURE``."""
    lo, hi = math.log(_MIN_TEMPERATURE), math.log(_MAX_TEMPERATURE)
    step = (hi - lo) / (_GRID_POINTS - 1)
    return [math.exp(lo + i * step) for i in range(_GRID_POINTS)]


def fit_temperature(confidences: Sequence[float], correct: Sequence[float]) -> float:
    """Fit the scalar temperature that minimizes binary log-loss.

    Coarse geometric grid search followed by a local golden-section refinement,
    which is deterministic and needs no gradients (so it works on the same
    stdlib-only footing as the rest of this module). Degenerate inputs where
    every example is right (or every example is wrong) carry no calibration
    signal at all; those return ``1.0`` rather than an extreme temperature.
    """
    _check_aligned(confidences, correct)
    confs = _as_floats(confidences)
    outcomes = _as_outcomes(correct)
    if all(hit >= 0.5 for hit in outcomes) or not any(hit >= 0.5 for hit in outcomes):
        return 1.0

    grid = _temperature_grid()
    losses = [_mean_log_loss_at(confs, outcomes, t) for t in grid]
    best = min(range(len(grid)), key=lambda i: (losses[i], grid[i]))
    best_t = grid[best]

    # Golden-section search inside the bracket around the grid winner.
    left = grid[max(0, best - 1)]
    right = grid[min(len(grid) - 1, best + 1)]
    if right - left <= 0.0:
        return best_t
    inv_phi = (math.sqrt(5.0) - 1.0) / 2.0
    a, b = left, right
    c = b - inv_phi * (b - a)
    d = a + inv_phi * (b - a)
    f_c = _mean_log_loss_at(confs, outcomes, c)
    f_d = _mean_log_loss_at(confs, outcomes, d)
    for _ in range(_REFINE_ROUNDS * 8):
        if f_c < f_d:
            b, d, f_d = d, c, f_c
            c = b - inv_phi * (b - a)
            f_c = _mean_log_loss_at(confs, outcomes, c)
        else:
            a, c, f_c = c, d, f_d
            d = a + inv_phi * (b - a)
            f_d = _mean_log_loss_at(confs, outcomes, d)
        if b - a < 1e-4:
            break

    # Never return something worse than the grid winner.
    candidate = (a + b) / 2.0
    if _mean_log_loss_at(confs, outcomes, candidate) > losses[best]:
        return best_t
    return candidate


# --------------------------------------------------------------------------
# Isotonic regression (pool adjacent violators)
# --------------------------------------------------------------------------

def fit_isotonic(
    confidences: Sequence[float],
    correct: Sequence[float],
) -> list[tuple[float, float]]:
    """Fit a monotone non-decreasing map confidence -> P(correct).

    Pool-adjacent-violators on the confidence-sorted sample. Duplicate
    confidences are merged first (each distinct score is one weighted
    observation), then adjacent blocks whose means violate monotonicity are
    pooled until the sequence is non-decreasing. The result is a list of
    ``(confidence, calibrated_confidence)`` knots, strictly increasing in x,
    suitable for :func:`apply_isotonic` and for JSON round-tripping.

    Fewer than two distinct confidence values cannot define a slope, so this
    returns a single knot holding the base rate (or an empty list for no data).
    """
    if len(confidences) != len(correct):
        raise ValueError(
            f"confidences ({len(confidences)}) and correct ({len(correct)}) "
            "must have the same length")
    if not confidences:
        return []

    confs = _as_floats(confidences)
    outcomes = _as_outcomes(correct)

    # Aggregate duplicates so each distinct score contributes one weighted point.
    grouped: dict[float, list[float]] = {}
    for conf, hit in zip(confs, outcomes, strict=True):
        bucket = grouped.setdefault(conf, [0.0, 0.0])
        bucket[0] += hit
        bucket[1] += 1.0
    xs = sorted(grouped)

    # PAV over blocks of (sum_hits, count); each block keeps its mean.
    blocks: list[list[float]] = []  # [sum_hits, count, n_points]
    for x in xs:
        hits, count = grouped[x]
        blocks.append([hits, count, 1.0])
        while len(blocks) > 1:
            prev, curr = blocks[-2], blocks[-1]
            if prev[0] / prev[1] <= curr[0] / curr[1]:
                break
            blocks[-2:] = [[prev[0] + curr[0], prev[1] + curr[1], prev[2] + curr[2]]]

    knots: list[tuple[float, float]] = []
    index = 0
    for hits, count, n_points in blocks:
        value = hits / count
        for _ in range(int(n_points)):
            knots.append((xs[index], value))
            index += 1
    return knots


def apply_isotonic(conf: float, knots: Sequence[tuple[float, float]]) -> float:
    """Map *conf* through isotonic *knots* with piecewise-linear interpolation.

    Values outside the fitted range are clamped to the end knots: extrapolating a
    calibration curve past the evidence it was fitted on is how calibrators end
    up confidently wrong. No knots means no fitted evidence, so the input passes
    through unchanged.
    """
    if not knots:
        return _clip(conf, 0.0, 1.0)
    if len(knots) == 1:
        return _clip(knots[0][1], 0.0, 1.0)

    value = float(conf)
    if value <= knots[0][0]:
        return _clip(knots[0][1], 0.0, 1.0)
    if value >= knots[-1][0]:
        return _clip(knots[-1][1], 0.0, 1.0)

    lo, hi = 0, len(knots) - 1
    while hi - lo > 1:  # binary search for the bracketing knots
        mid = (lo + hi) // 2
        if knots[mid][0] <= value:
            lo = mid
        else:
            hi = mid
    x0, y0 = knots[lo]
    x1, y1 = knots[hi]
    if x1 <= x0:  # identical x after a merge; the later knot wins
        return _clip(y1, 0.0, 1.0)
    weight = (value - x0) / (x1 - x0)
    return _clip(y0 + weight * (y1 - y0), 0.0, 1.0)


# --------------------------------------------------------------------------
# Calibrator
# --------------------------------------------------------------------------

@dataclass
class Calibrator:
    """A fitted confidence map plus the abstention threshold that uses it.

    ``threshold`` is the *calibrated* confidence below which the caller should
    abstain. Keeping the threshold on the calibrator (instead of hard-coding it
    at a call site) means a route-to-human decision can be tuned on validation
    data, serialized with the model, and replayed exactly.
    """

    method: CalibrationMethod = "identity"
    temperature: float = 1.0
    knots: list[tuple[float, float]] = field(default_factory=list)
    threshold: float = 0.5

    # -- fitting -----------------------------------------------------------
    def fit(
        self,
        confidences: Sequence[float],
        correct: Sequence[float],
        method: CalibrationMethod = "temperature",
        threshold: float = 0.5,
    ) -> Calibrator:
        """Fit *method* on labelled scores and return ``self`` (fluent style)."""
        if method not in ("temperature", "isotonic", "identity"):
            raise ValueError(
                f"unknown calibration method {method!r}; "
                "expected temperature, isotonic or identity")
        if not 0.0 <= float(threshold) <= 1.0:
            raise ValueError(f"threshold must be in [0, 1], got {threshold!r}")

        self.method = method
        self.threshold = float(threshold)
        self.temperature = 1.0
        self.knots = []

        if method == "identity":
            _check_aligned(confidences, correct)  # still validate the sample
            return self
        if method == "temperature":
            self.temperature = fit_temperature(confidences, correct)
        else:
            self.knots = fit_isotonic(confidences, correct)
        return self

    # -- inference ---------------------------------------------------------
    def calibrate(self, conf: float) -> float:
        """Map a raw model confidence through the fitted calibration."""
        if self.method == "temperature":
            return temperature_scale(conf, self.temperature)
        if self.method == "isotonic":
            return apply_isotonic(conf, self.knots)
        return _clip(conf, 0.0, 1.0)

    def abstain(self, conf: float | None) -> bool:
        """True when the calibrated confidence falls below ``threshold``.

        ``None`` means the backend could not produce a score at all; that is
        treated as "not confident" and abstains, because a routing decision made
        on missing evidence should escalate to a human rather than auto-accept.
        """
        if conf is None:
            return True
        return self.calibrate(conf) < self.threshold

    # -- persistence -------------------------------------------------------
    def to_dict(self) -> dict[str, object]:
        """JSON-safe snapshot; ``knots`` becomes a list of two-element lists."""
        return {
            "method": self.method,
            "temperature": float(self.temperature),
            "knots": [[float(x), float(y)] for x, y in self.knots],
            "threshold": float(self.threshold),
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> Calibrator:
        """Rebuild a calibrator from :meth:`to_dict` output (or a JSON object)."""
        method = data.get("method", "identity")
        if method not in ("temperature", "isotonic", "identity"):
            raise ValueError(f"unknown calibration method {method!r}")
        raw_knots = data.get("knots") or []
        knots: list[tuple[float, float]] = []
        for pair in raw_knots:  # tolerate lists, tuples and dicts
            if isinstance(pair, dict):
                x, y = pair.get("x"), pair.get("y")
            else:
                try:
                    x, y = pair  # type: ignore[misc]
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"malformed isotonic knot: {pair!r}") from exc
            if x is None or y is None:
                raise ValueError(f"malformed isotonic knot: {pair!r}")
            knots.append((float(x), float(y)))
        temperature = float(data.get("temperature", 1.0))  # type: ignore[arg-type]
        threshold = float(data.get("threshold", 0.5))  # type: ignore[arg-type]
        if temperature <= 0.0 or not math.isfinite(temperature):
            raise ValueError(f"temperature must be positive and finite, got {temperature!r}")
        if not 0.0 <= threshold <= 1.0:
            raise ValueError(f"threshold must be in [0, 1], got {threshold!r}")
        return cls(
            method=method,  # type: ignore[arg-type]
            temperature=temperature,
            knots=knots,
            threshold=threshold,
        )
