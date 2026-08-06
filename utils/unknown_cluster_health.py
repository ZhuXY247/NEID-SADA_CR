"""The single Stage-3 policy owner for unknown-cluster capacity health."""

from dataclasses import dataclass

import torch

from utils.assignment_statistics import unknown_mass_weighted_semantic_score
from utils.centroid_refinement import unknown_occupancy_stats


@dataclass(frozen=True)
class UnknownCapacitySnapshot:
    """Capacity signals derived from one canonical model probability table."""

    probabilities: torch.Tensor
    n_known: int

    def __post_init__(self):
        probabilities = torch.as_tensor(
            self.probabilities, dtype=torch.float64
        ).detach().cpu()
        if probabilities.ndim != 2 or probabilities.size(0) == 0:
            raise ValueError("Canonical p must be a non-empty probability matrix.")
        if not 0 <= int(self.n_known) < probabilities.size(1):
            raise ValueError("n_known must leave at least one unknown row.")
        if not torch.isfinite(probabilities).all() or bool(
            (probabilities < 0).any()
        ):
            raise ValueError("Canonical p must be finite and non-negative.")
        if not torch.allclose(
            probabilities.sum(dim=1),
            torch.ones(probabilities.size(0), dtype=probabilities.dtype),
            atol=1e-5,
        ):
            raise ValueError("Every canonical p row must sum to one.")
        object.__setattr__(self, "probabilities", probabilities)
        object.__setattr__(self, "n_known", int(self.n_known))

    @property
    def num_unknown(self):
        return self.probabilities.size(1) - self.n_known

    def summary(self):
        p = self.probabilities
        hard = torch.bincount(p.argmax(dim=1), minlength=p.size(1)).to(torch.float64)
        soft = p.sum(dim=0)
        hard_total = hard.sum().clamp_min(1e-12)
        soft_total = soft.sum().clamp_min(1e-12)
        hard_unknown = hard[self.n_known :]
        soft_unknown = soft[self.n_known :]
        return {
            "hard_unknown_fraction": float(hard_unknown.sum().div(hard_total).item()),
            "soft_unknown_fraction": float(soft_unknown.sum().div(soft_total).item()),
            "hard_unknown_stats": unknown_occupancy_stats(hard_unknown),
            "soft_unknown_stats": unknown_occupancy_stats(soft_unknown),
        }

    def anchor_issues(
        self,
        min_soft_share=1e-4,
        min_branch_fraction=1e-4,
        require_all_rows=True,
    ):
        summary = self.summary()
        issues = []
        if summary["hard_unknown_fraction"] <= 0.0:
            issues.append("zero_unknown_hard_branch")
        if summary["soft_unknown_fraction"] < float(min_branch_fraction):
            issues.append("low_unknown_soft_branch")
        if bool(require_all_rows):
            if summary["hard_unknown_stats"]["hard_zero_count"]:
                issues.append("hard_zero_unknown_row")
            if summary["soft_unknown_stats"]["min_share"] < float(min_soft_share):
                issues.append("low_unknown_soft_row")
        return issues


def unknown_semantic_score(snapshot):
    """Compute the diagnostic-only unknown-mass-weighted confidence score."""
    if not isinstance(snapshot, UnknownCapacitySnapshot):
        raise TypeError("snapshot must be an UnknownCapacitySnapshot.")
    return float(
        unknown_mass_weighted_semantic_score(
            snapshot.probabilities, snapshot.n_known
        ).item()
    )


@dataclass(frozen=True)
class CapacityDecision:
    action: str
    reason: str
    rows: tuple = ()
    update_last_healthy: bool = False
    status: dict = None


class UnknownClusterHealthController:
    """Cross-epoch state machine for capacity recovery and rollback decisions."""

    def __init__(
        self,
        anchor,
        *,
        branch_min_anchor_ratio=0.55,
        row_severe_anchor_ratio=0.10,
        row_joint_anchor_ratio=0.20,
        capacity_patience=2,
        recovery_confirm_epochs=2,
        recovery_enabled=True,
        row_control_enabled=True,
    ):
        if not isinstance(anchor, UnknownCapacitySnapshot):
            raise TypeError("anchor must be an UnknownCapacitySnapshot.")
        if int(capacity_patience) <= 0 or int(recovery_confirm_epochs) <= 0:
            raise ValueError("Capacity patience values must be positive.")
        if not 0.0 <= float(branch_min_anchor_ratio) <= 1.0:
            raise ValueError("branch_min_anchor_ratio must be in [0, 1].")
        if not (
            0.0
            <= float(row_severe_anchor_ratio)
            <= float(row_joint_anchor_ratio)
            <= 1.0
        ):
            raise ValueError(
                "Row capacity ratios must satisfy 0 <= severe <= joint <= 1."
            )
        self.anchor_summary = anchor.summary()
        self.num_unknown = anchor.num_unknown
        self.branch_min_anchor_ratio = float(branch_min_anchor_ratio)
        self.row_severe_anchor_ratio = float(row_severe_anchor_ratio)
        self.row_joint_anchor_ratio = float(row_joint_anchor_ratio)
        self.capacity_patience = int(capacity_patience)
        self.recovery_confirm_epochs = int(recovery_confirm_epochs)
        self.recovery_enabled = bool(recovery_enabled)
        self.row_control_enabled = bool(row_control_enabled)
        self.row_bad_streak = torch.zeros(self.num_unknown, dtype=torch.long)
        self.global_bad_streak = 0
        self.recovering = False
        self.recovery_bad_streak = 0
        self.recovery_healthy_streak = 0
        self.recovered_rows_in_episode = set()

    @classmethod
    def from_args(cls, args, anchor):
        return cls(
            anchor,
            branch_min_anchor_ratio=float(
                getattr(args, "capacity_branch_min_anchor_ratio", 0.55)
            ),
            row_severe_anchor_ratio=float(
                getattr(args, "capacity_row_severe_anchor_ratio", 0.10)
            ),
            row_joint_anchor_ratio=float(
                getattr(args, "capacity_row_joint_anchor_ratio", 0.20)
            ),
            capacity_patience=int(getattr(args, "capacity_patience", 2)),
            recovery_confirm_epochs=int(
                getattr(args, "capacity_recovery_confirm_epochs", 2)
            ),
            recovery_enabled=bool(int(getattr(args, "unknown_reseed_enabled", 1))),
            row_control_enabled=not bool(
                int(getattr(args, "prototype_grouping_enabled", 0))
            ),
        )

    @staticmethod
    def _ratios(current, anchor):
        current = torch.tensor(current, dtype=torch.float64)
        anchor = torch.tensor(anchor, dtype=torch.float64)
        ratios = torch.ones_like(current)
        positive = anchor > 0.0
        ratios[positive] = current[positive] / anchor[positive]
        return ratios

    def assess(self, snapshot):
        if snapshot.num_unknown != self.num_unknown:
            raise ValueError("Unknown-row count changed during Stage 3.")
        summary = snapshot.summary()
        hard_ratio = self._ratios(
            summary["hard_unknown_stats"]["conditional_shares"],
            self.anchor_summary["hard_unknown_stats"]["conditional_shares"],
        )
        soft_ratio = self._ratios(
            summary["soft_unknown_stats"]["conditional_shares"],
            self.anchor_summary["soft_unknown_stats"]["conditional_shares"],
        )
        hard_severe = hard_ratio < self.row_severe_anchor_ratio
        soft_severe = soft_ratio < self.row_severe_anchor_ratio
        joint_bad = (
            (hard_ratio < self.row_joint_anchor_ratio)
            & (soft_ratio < self.row_joint_anchor_ratio)
        )
        row_bad = hard_severe | soft_severe | joint_bad
        hard_branch_ratio = summary["hard_unknown_fraction"] / max(
            self.anchor_summary["hard_unknown_fraction"], 1e-12
        )
        soft_branch_ratio = summary["soft_unknown_fraction"] / max(
            self.anchor_summary["soft_unknown_fraction"], 1e-12
        )
        hard_branch_below = (
            hard_branch_ratio < self.branch_min_anchor_ratio
        )
        soft_branch_below = (
            soft_branch_ratio < self.branch_min_anchor_ratio
        )
        # Hard top-1 occupancy can move sharply while the soft branch remains
        # healthy when samples sit near the known/unknown boundary. A single
        # channel drop is diagnostic; global collapse requires both.
        global_bad = hard_branch_below and soft_branch_below
        branch_warning = hard_branch_below or soft_branch_below
        rows = tuple(
            int(row)
            for row in torch.nonzero(row_bad, as_tuple=False).squeeze(1).tolist()
        )
        return {
            **summary,
            "hard_branch_anchor_ratio": float(hard_branch_ratio),
            "soft_branch_anchor_ratio": float(soft_branch_ratio),
            "hard_branch_below_threshold": bool(hard_branch_below),
            "soft_branch_below_threshold": bool(soft_branch_below),
            "branch_warning": bool(branch_warning),
            "hard_row_anchor_ratios": hard_ratio.tolist(),
            "soft_row_anchor_ratios": soft_ratio.tolist(),
            "bad_rows": list(rows),
            "global_bad": bool(global_bad),
            "row_control_enabled": bool(self.row_control_enabled),
            "bad": bool(global_bad or (self.row_control_enabled and rows)),
        }

    def step(self, snapshot, *, enforce=True):
        """Advance the single controller state machine by one canonical p pass."""
        status = self.assess(snapshot)
        if not bool(enforce):
            # Warm-up observations do not consume patience. They may refresh
            # the rollback point when there is no true joint/row collapse.
            self.row_bad_streak.zero_()
            self.global_bad_streak = 0
            if status["bad"]:
                return CapacityDecision(
                    "wait", "capacity_grace_warning", status=status
                )
            reason = (
                "capacity_grace_branch_warning"
                if status["branch_warning"]
                else "capacity_grace_healthy"
            )
            return CapacityDecision(
                "healthy",
                reason,
                update_last_healthy=True,
                status=status,
            )
        bad_rows = tuple(status["bad_rows"])
        bad_mask = torch.zeros(self.num_unknown, dtype=torch.bool)
        if bad_rows and self.row_control_enabled:
            bad_mask[list(bad_rows)] = True
        self.row_bad_streak = torch.where(
            bad_mask,
            self.row_bad_streak + 1,
            torch.zeros_like(self.row_bad_streak),
        )
        self.global_bad_streak = self.global_bad_streak + 1 if status["global_bad"] else 0
        persistent_rows = tuple(
            int(row)
            for row in torch.nonzero(
                self.row_bad_streak >= self.capacity_patience, as_tuple=False
            ).squeeze(1).tolist()
        ) if self.row_control_enabled else ()
        persistent_global = self.global_bad_streak >= self.capacity_patience

        if self.recovering:
            if status["bad"]:
                self.recovery_bad_streak += 1
                self.recovery_healthy_streak = 0
                if self.recovery_bad_streak >= self.capacity_patience:
                    return CapacityDecision(
                        "stop", "recovery_failed", status=status
                    )
                return CapacityDecision("wait", "recovering", status=status)
            self.recovery_bad_streak = 0
            self.recovery_healthy_streak += 1
            if self.recovery_healthy_streak < self.recovery_confirm_epochs:
                return CapacityDecision(
                    "wait", "recovery_confirmation", status=status
                )
            self.recovering = False
            self.recovery_healthy_streak = 0
            self.recovered_rows_in_episode.clear()
            return CapacityDecision(
                "healthy", "recovery_confirmed", update_last_healthy=True, status=status
            )

        if not status["bad"]:
            reason = (
                "capacity_branch_warning"
                if status["branch_warning"]
                else "capacity_healthy"
            )
            return CapacityDecision(
                "healthy", reason, update_last_healthy=True, status=status
            )
        if not (persistent_global or persistent_rows):
            return CapacityDecision("wait", "capacity_warning", status=status)
        if persistent_global:
            return CapacityDecision("stop", "global_capacity_collapse", status=status)
        if len(persistent_rows) != 1:
            return CapacityDecision("stop", "multiple_rows_exhausted", status=status)
        row = persistent_rows[0]
        if not self.recovery_enabled:
            return CapacityDecision("stop", "row_exhausted_recovery_disabled", status=status)
        if row in self.recovered_rows_in_episode:
            return CapacityDecision("stop", "row_recovery_repeated", status=status)
        self.recovered_rows_in_episode.add(row)
        self.recovering = True
        self.recovery_bad_streak = 0
        self.recovery_healthy_streak = 0
        return CapacityDecision(
            "recover", "single_row_exhausted", rows=(row,), status=status
        )
