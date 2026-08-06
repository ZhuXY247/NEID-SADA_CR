"""Pure probability statistics shared by assignment learning and diagnostics."""

import math

import torch


def normalized_categorical_confidence(probabilities):
    """Return ``1 - normalized entropy`` for each probability row."""
    probabilities = torch.as_tensor(probabilities)
    if probabilities.ndim != 2 or probabilities.size(0) == 0:
        raise ValueError("Probabilities must be a non-empty [N, K] matrix.")
    if not torch.isfinite(probabilities).all() or bool((probabilities < 0).any()):
        raise ValueError("Probabilities must be finite and non-negative.")
    if probabilities.size(1) == 1:
        return torch.ones(
            probabilities.size(0),
            dtype=probabilities.dtype,
            device=probabilities.device,
        )
    row_mass = probabilities.sum(dim=1, keepdim=True)
    normalized = probabilities / row_mass.clamp_min(1e-12)
    entropy = -torch.sum(
        normalized * torch.log(normalized.clamp_min(1e-12)), dim=1
    )
    confidence = 1.0 - entropy / math.log(probabilities.size(1))
    return torch.where(
        row_mass.squeeze(1) > 1e-12,
        confidence.clamp(0.0, 1.0),
        torch.zeros_like(confidence),
    )


def unknown_conditional_confidence(probabilities, n_known):
    """Measure how clearly each row chooses within the unknown branch.

    This statistic ignores the known/unknown branch mass.  The branch mass is
    already present in ``q`` itself, so multiplying by it again would square
    the novelty gate and suppress valid low-mass tail evidence.
    """
    probabilities = torch.as_tensor(probabilities)
    if probabilities.ndim != 2:
        raise ValueError("Probabilities must have shape [N, K].")
    n_known = int(n_known)
    if not 0 <= n_known < probabilities.size(1):
        raise ValueError("n_known must leave at least one unknown column.")
    return normalized_categorical_confidence(probabilities[:, n_known:])


def known_conditional_confidence(probabilities, n_known):
    """Measure how clearly each row chooses within the known branch.

    The known branch mass remains in ``q`` itself.  This confidence only
    prevents a known-ambiguous unlabeled sample from dragging several known
    centroids toward the same feature direction.
    """
    probabilities = torch.as_tensor(probabilities)
    if probabilities.ndim != 2:
        raise ValueError("Probabilities must have shape [N, K].")
    n_known = int(n_known)
    if not 0 < n_known <= probabilities.size(1):
        raise ValueError("n_known must select at least one known column.")
    return normalized_categorical_confidence(probabilities[:, :n_known])


def unknown_mass_weighted_semantic_score(probabilities, n_known):
    """Aggregate unknown conditional confidence using unknown branch mass."""
    probabilities = torch.as_tensor(probabilities)
    confidence = unknown_conditional_confidence(probabilities, n_known)
    unknown_mass = probabilities[:, int(n_known) :].sum(dim=1)
    return (
        (unknown_mass * confidence)
        .sum()
        .div(unknown_mass.sum().clamp_min(1e-12))
    )
