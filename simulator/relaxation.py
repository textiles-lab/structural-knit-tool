from dataclasses import dataclass
from typing import Optional

from .model import force_residuals


RELAXATION_CRITERION_NAME = "quasistatic_force_residual"
EPSILON = 1e-12


def safe_fraction(numerator, denominator):
    denominator = float(denominator or 0.0)
    if abs(denominator) < EPSILON:
        return None
    return float(numerator) / denominator


@dataclass(frozen=True)
class ForceResidualStats:
    max_force_residual: float
    rms_force_residual: float

    def as_dict(self):
        return {
            "max_force_residual": self.max_force_residual,
            "rms_force_residual": self.rms_force_residual,
        }


@dataclass(frozen=True)
class RelaxationStatus:
    relative_rms_force_residual: Optional[float]
    rms_force_threshold: float
    absolute_force_converged: bool
    relative_force_converged: bool
    force_converged: bool

    def as_dict(self):
        return {
            "relative_rms_force_residual": self.relative_rms_force_residual,
            "rms_force_threshold": self.rms_force_threshold,
            "absolute_force_converged": self.absolute_force_converged,
            "relative_force_converged": self.relative_force_converged,
            "force_converged": self.force_converged,
        }


@dataclass(frozen=True)
class QuasiStaticRelaxationCriterion:
    absolute_rms_force_tolerance: float
    relative_rms_force_tolerance: float
    consecutive_steps: int

    @classmethod
    def from_settings(cls, settings):
        return cls(
            absolute_rms_force_tolerance=settings.absolute_force_residual_threshold,
            relative_rms_force_tolerance=settings.relative_force_residual_threshold,
            consecutive_steps=max(1, int(settings.relaxation_consecutive_steps)),
        )

    def rms_force_threshold(self, initial_rms_force_residual):
        relative_threshold = None
        if (
            initial_rms_force_residual is not None
            and abs(float(initial_rms_force_residual)) >= EPSILON
        ):
            relative_threshold = (
                self.relative_rms_force_tolerance
                * float(initial_rms_force_residual)
            )

        if relative_threshold is None:
            return self.absolute_rms_force_tolerance
        return max(self.absolute_rms_force_tolerance, relative_threshold)

    def evaluate(
        self,
        rms_force_residual,
        initial_rms_force_residual,
    ):
        relative_rms_force_residual = safe_fraction(
            rms_force_residual,
            initial_rms_force_residual,
        )
        rms_force_threshold = self.rms_force_threshold(
            initial_rms_force_residual
        )
        absolute_force_converged = (
            rms_force_residual < self.absolute_rms_force_tolerance
        )
        relative_force_converged = (
            relative_rms_force_residual is not None
            and relative_rms_force_residual < self.relative_rms_force_tolerance
        )
        force_converged = rms_force_residual < rms_force_threshold

        return RelaxationStatus(
            relative_rms_force_residual=relative_rms_force_residual,
            rms_force_threshold=rms_force_threshold,
            absolute_force_converged=absolute_force_converged,
            relative_force_converged=relative_force_converged,
            force_converged=force_converged,
        )

    def as_metrics(self):
        return {
            "relaxation_criterion": RELAXATION_CRITERION_NAME,
            "force_residual_threshold_policy": (
                "rms_force < max(abs_tol, rel_tol * initial_rms_force)"
            ),
            "absolute_force_residual_threshold": (
                self.absolute_rms_force_tolerance
            ),
            "relative_force_residual_threshold": (
                self.relative_rms_force_tolerance
            ),
            "relaxation_consecutive_steps": self.consecutive_steps,
        }


@dataclass
class QuasiStaticRelaxationProgress:
    criterion: QuasiStaticRelaxationCriterion
    converged_step_count: int = 0
    relaxed: bool = False

    def reset(self):
        self.converged_step_count = 0
        self.relaxed = False

    def update(self, status):
        if status.force_converged:
            self.converged_step_count += 1
        else:
            self.converged_step_count = 0
        self.relaxed = self.converged_step_count >= self.criterion.consecutive_steps
        return self.relaxed


def force_residual_stats(current_nodes, rest_nodes, physics, k_values):
    max_force_residual, rms_force_residual = force_residuals(
        current_nodes,
        rest_nodes,
        physics,
        k_values,
    )
    return ForceResidualStats(
        max_force_residual=float(max_force_residual),
        rms_force_residual=float(rms_force_residual),
    )
