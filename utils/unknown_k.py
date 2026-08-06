"""Conservative active-set estimation for future unknown-K discovery."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class UnknownKDecision:
    active_unknown_rows: tuple
    redundant_pairs: tuple
    low_mass_rows: tuple

    @property
    def estimated_unknown_k(self):
        return len(self.active_unknown_rows)


def estimate_active_unknown_set(
    centroids,
    masses,
    n_known,
    duplicate_similarity=0.97,
    low_mass_ratio=0.02,
):
    """Estimate active unknown rows without pruning tail clusters by mass alone.

    A small cluster is removed only when it is also geometrically redundant.
    This is intentionally conservative: split/merge training can consume this
    decision later, while fixed-K experiments use it only as a diagnostic.
    """
    centroids = F.normalize(torch.as_tensor(centroids).float().cpu(), dim=1)
    masses = torch.as_tensor(masses).float().cpu()
    n_known = int(n_known)
    unknown = centroids[n_known:]
    unknown_mass = masses[n_known:]
    if unknown.size(0) == 0:
        return UnknownKDecision((), (), ())
    mean_mass = unknown_mass.mean().clamp_min(1e-8)
    low_mass = set(
        torch.nonzero(
            unknown_mass < mean_mass * float(low_mass_ratio), as_tuple=False
        ).squeeze(1).tolist()
    )
    similarities = unknown @ unknown.T
    similarities.fill_diagonal_(-1.0)
    redundant_pairs = []
    inactive = set()
    pairs = torch.nonzero(
        torch.triu(similarities, diagonal=1) >= float(duplicate_similarity),
        as_tuple=False,
    )
    for left, right in pairs.tolist():
        redundant_pairs.append((int(left), int(right)))
        if left in inactive or right in inactive:
            continue
        if left in low_mass or right in low_mass:
            loser = left if unknown_mass[left] <= unknown_mass[right] else right
            inactive.add(int(loser))
    active = tuple(
        row for row in range(unknown.size(0)) if row not in inactive
    )
    return UnknownKDecision(
        active_unknown_rows=active,
        redundant_pairs=tuple(redundant_pairs),
        low_mass_rows=tuple(sorted(low_mass)),
    )
