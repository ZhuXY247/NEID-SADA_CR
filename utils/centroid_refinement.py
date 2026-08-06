"""Mechanical centroid operations used by the Stage-3 learner/controller."""

import torch
import torch.nn.functional as F


def _normalize_rows(tensor):
    tensor = torch.as_tensor(tensor, dtype=torch.float32).detach().cpu()
    if tensor.ndim != 2 or not torch.isfinite(tensor).all():
        raise ValueError("Expected a finite two-dimensional tensor.")
    return F.normalize(tensor, dim=1)


def fixed_responsibility_distortion(features, responsibilities, centroids):
    """Return mean spherical distortion for one fixed responsibility table."""
    features = _normalize_rows(features)
    centroids = _normalize_rows(centroids)
    responsibilities = torch.as_tensor(
        responsibilities, dtype=torch.float32
    ).detach().cpu()
    if responsibilities.shape != (features.size(0), centroids.size(0)):
        raise ValueError("Responsibilities must have shape [samples, centroids].")
    if not torch.isfinite(responsibilities).all() or bool(
        (responsibilities < 0).any()
    ):
        raise ValueError("Responsibilities must be finite and non-negative.")
    distances = (2.0 - 2.0 * features @ centroids.T).clamp_min(0.0)
    return torch.sum(responsibilities * distances) / max(features.size(0), 1)


def unknown_distance_diagnostics(unknown_centroids):
    """Describe centre proximity without making a training decision."""
    unknown = _normalize_rows(unknown_centroids)
    if unknown.size(0) < 2:
        return {"min_nn_distance": None, "max_nn_cosine": None}
    distances = (2.0 - 2.0 * unknown @ unknown.T).clamp_min(0.0)
    distances.fill_diagonal_(float("inf"))
    min_distance = float(distances.min().item())
    return {
        "min_nn_distance": min_distance,
        "max_nn_cosine": float(1.0 - 0.5 * min_distance),
    }


def unknown_occupancy_stats(unknown_masses):
    """Summarize a non-negative mass vector within the unknown branch."""
    masses = torch.as_tensor(unknown_masses, dtype=torch.float64).detach().cpu()
    if masses.ndim != 1 or masses.numel() == 0:
        raise ValueError("unknown_masses must be a non-empty vector.")
    if not torch.isfinite(masses).all() or bool((masses < 0).any()):
        raise ValueError("unknown_masses must be finite and non-negative.")

    total_mass = float(masses.sum().item())
    if total_mass <= 0.0:
        shares = torch.zeros_like(masses)
        effective_k = 0.0
        inverse_simpson = 0.0
    else:
        shares = masses / total_mass
        positive = shares > 0
        entropy = -(shares[positive] * shares[positive].log()).sum()
        effective_k = float(entropy.exp().item())
        inverse_simpson = float((1.0 / shares.square().sum()).item())
    sorted_shares = torch.sort(shares, descending=True).values
    maximum = float(shares.max().item())
    minimum = float(shares.min().item())
    hard_zero = torch.nonzero(masses == 0, as_tuple=False).squeeze(1).tolist()
    return {
        "total_mass": total_mass,
        "conditional_shares": [float(value) for value in shares.tolist()],
        "effective_k": effective_k,
        "inverse_simpson": inverse_simpson,
        "top1_share": float(sorted_shares[0].item()),
        "top2_share": float(sorted_shares[: min(2, shares.numel())].sum().item()),
        "min_share": minimum,
        "max_share": maximum,
        "minmax_ratio": minimum / maximum if maximum > 0.0 else 0.0,
        "hard_zero": [int(index) for index in hard_zero],
        "hard_zero_count": len(hard_zero),
    }


def build_anchored_known_responsibilities(
    assignments,
    labels,
    known_confidence,
    n_known,
    *,
    labeled_anchor_weight=0.5,
    mass_epsilon=1e-8,
):
    """Build a class-balanced known M-step objective with a fixed label anchor.

    Each known class receives the same total objective mass.  Within a class,
    labeled one-hot evidence and unlabeled soft-q evidence are normalized
    independently before they are mixed.  Consequently, unlabeled dataset
    size or head-class occupancy cannot dilute the configured labeled share.
    Unknown columns are intentionally zero because this table is owned only by
    the known-centroid M-step.
    """
    assignments = torch.as_tensor(
        assignments, dtype=torch.float32
    ).detach().cpu()
    labels = torch.as_tensor(labels, dtype=torch.long).detach().cpu()
    known_confidence = torch.as_tensor(
        known_confidence, dtype=torch.float32
    ).detach().cpu()
    n_known = int(n_known)
    anchor = float(labeled_anchor_weight)
    epsilon = float(mass_epsilon)

    if assignments.ndim != 2 or assignments.size(0) == 0:
        raise ValueError("assignments must be a non-empty [samples, prototypes] table.")
    if not 0 < n_known <= assignments.size(1):
        raise ValueError("n_known must select at least one assignment column.")
    if labels.shape != (assignments.size(0),):
        raise ValueError("labels must align with assignment rows.")
    if known_confidence.shape != (assignments.size(0),):
        raise ValueError("known_confidence must align with assignment rows.")
    if not 0.0 < anchor <= 1.0:
        raise ValueError("labeled_anchor_weight must be in (0, 1].")
    if epsilon <= 0.0:
        raise ValueError("mass_epsilon must be positive.")
    if not torch.isfinite(assignments).all() or bool((assignments < 0).any()):
        raise ValueError("assignments must be finite and non-negative.")
    if not torch.isfinite(known_confidence).all() or bool(
        (known_confidence < 0).any()
    ):
        raise ValueError("known_confidence must be finite and non-negative.")
    if bool((labels < -1).any()) or bool((labels >= n_known).any()):
        raise ValueError("labels must be -1 or a known-class index.")

    labeled_mask = labels >= 0
    unlabeled_mask = ~labeled_mask
    labeled_weights = torch.zeros(assignments.size(0), n_known)
    if labeled_mask.any():
        labeled_weights[
            labeled_mask, labels[labeled_mask]
        ] = 1.0
    labeled_mass = labeled_weights.sum(dim=0)
    missing_labeled = torch.nonzero(
        labeled_mass <= epsilon, as_tuple=False
    ).squeeze(1)
    if missing_labeled.numel():
        raise ValueError(
            "Every known class needs labeled evidence; missing rows="
            f"{missing_labeled.tolist()}."
        )

    pseudo_weights = torch.zeros_like(labeled_weights)
    if unlabeled_mask.any():
        pseudo_weights[unlabeled_mask] = (
            assignments[unlabeled_mask, :n_known]
            * known_confidence[unlabeled_mask].unsqueeze(1)
        )
    pseudo_mass = pseudo_weights.sum(dim=0)
    pseudo_available = pseudo_mass > epsilon

    labeled_distribution = labeled_weights / labeled_mass.unsqueeze(0)
    pseudo_distribution = torch.zeros_like(pseudo_weights)
    if pseudo_available.any():
        pseudo_distribution[:, pseudo_available] = (
            pseudo_weights[:, pseudo_available]
            / pseudo_mass[pseudo_available].unsqueeze(0)
        )

    effective_labeled_fraction = torch.ones(n_known)
    effective_labeled_fraction[pseudo_available] = anchor
    known_objective = (
        effective_labeled_fraction.unsqueeze(0) * labeled_distribution
        + (1.0 - effective_labeled_fraction).unsqueeze(0)
        * pseudo_distribution
    )
    # Preserve an O(1) distortion scale while giving each known class equal
    # total mass.  This does not change any class target direction.
    per_class_mass = float(assignments.size(0)) / float(n_known)
    known_objective = known_objective * per_class_mass
    anchored = torch.zeros_like(assignments)
    anchored[:, :n_known] = known_objective

    effective_total = known_objective.sum(dim=0)
    effective_labeled_mass = (
        effective_labeled_fraction * per_class_mass
    )
    return anchored, {
        "labeled_anchor_weight": anchor,
        "raw_labeled_mass": [float(value) for value in labeled_mass.tolist()],
        "raw_pseudo_mass": [float(value) for value in pseudo_mass.tolist()],
        "effective_labeled_fraction": [
            float(value) for value in effective_labeled_fraction.tolist()
        ],
        "effective_labeled_mass": [
            float(value) for value in effective_labeled_mass.tolist()
        ],
        "effective_total_mass": [
            float(value) for value in effective_total.tolist()
        ],
        "pseudo_missing_rows": [
            int(row)
            for row in torch.nonzero(
                ~pseudo_available, as_tuple=False
            ).squeeze(1).tolist()
        ],
    }


def known_soft_mean_m_step(
    features,
    responsibilities,
    centroids,
    n_known,
    *,
    centroid_ema=0.9,
    numerical_tolerance=1e-6,
):
    """Move known rows toward the supplied anchored responsibility means.

    The caller owns the labeled/pseudo mixture.  This executor performs one
    non-parametric EMA and commits the table only when that same anchored
    fixed-responsibility distortion does not increase.
    """
    n_known = int(n_known)
    if not 0 < n_known <= torch.as_tensor(centroids).size(0):
        raise ValueError("n_known must select at least one centroid row.")
    if not 0.0 <= float(centroid_ema) < 1.0:
        raise ValueError("known centroid_ema must be in [0, 1).")
    if float(numerical_tolerance) < 0.0:
        raise ValueError("numerical_tolerance must be non-negative.")

    features = _normalize_rows(features)
    original = _normalize_rows(centroids)
    responsibilities = torch.as_tensor(
        responsibilities, dtype=torch.float32
    ).detach().cpu()
    if responsibilities.shape != (features.size(0), original.size(0)):
        raise ValueError("Responsibilities must have shape [samples, centroids].")
    if not torch.isfinite(responsibilities).all() or bool(
        (responsibilities < 0).any()
    ):
        raise ValueError("Responsibilities must be finite and non-negative.")

    before = float(
        fixed_responsibility_distortion(features, responsibilities, original)
    )
    candidate = original.clone()
    known_weights = responsibilities[:, :n_known]
    masses = known_weights.sum(dim=0)
    weighted_sums = known_weights.T @ features
    valid = (masses > 1e-8) & (weighted_sums.norm(dim=1) > 1e-8)
    if valid.any():
        means = F.normalize(
            weighted_sums[valid] / masses[valid].unsqueeze(1), dim=1
        )
        old = original[:n_known][valid]
        candidate_known = candidate[:n_known].clone()
        candidate_known[valid] = F.normalize(
            float(centroid_ema) * old
            + (1.0 - float(centroid_ema)) * means,
            dim=1,
        )
        candidate[:n_known] = candidate_known

    candidate_finite = bool(torch.isfinite(candidate).all())
    candidate_distortion = (
        float(fixed_responsibility_distortion(features, responsibilities, candidate))
        if candidate_finite
        else float("nan")
    )
    allowed = before + float(numerical_tolerance) * max(1.0, abs(before))
    before_finite = bool(torch.isfinite(torch.tensor(before)))
    valid_candidate = (
        before_finite and candidate_finite and candidate_distortion <= allowed
    )
    invalid_reason = None
    if not before_finite:
        invalid_reason = "non_finite_fixed_q_distortion"
    elif not candidate_finite:
        invalid_reason = "non_finite_centroid_candidate"
    elif candidate_distortion > allowed:
        invalid_reason = "fixed_q_distortion_increase"
    committed = candidate if valid_candidate else original

    moved = 1.0 - F.cosine_similarity(
        original[:n_known][valid], candidate[:n_known][valid], dim=1
    )
    return committed, {
        "valid": bool(valid_candidate),
        "invalid_reason": invalid_reason,
        "centroid_ema": float(centroid_ema),
        "candidate_shift": float(moved.mean().item()) if moved.numel() else 0.0,
        "updated_rows": [
            int(row)
            for row in torch.nonzero(valid, as_tuple=False).squeeze(1).tolist()
        ],
        "zero_mass_rows": [
            int(row)
            for row in torch.nonzero(~valid, as_tuple=False).squeeze(1).tolist()
        ],
        "distortion_before": before,
        "distortion_candidate": candidate_distortion,
        "distortion_after": candidate_distortion if valid_candidate else before,
    }


def unknown_soft_mean_m_step(
    features,
    responsibilities,
    centroids,
    n_known,
    *,
    centroid_ema=0.9,
    numerical_tolerance=1e-6,
):
    """Perform one all-or-nothing unknown soft-mean/EMA update.

    The supplied responsibility table is the epoch's sole assignment target.
    Zero-mass rows are left unchanged and reported to the capacity controller.
    Distance is diagnostic only; it never rejects, freezes, or backtracks rows.
    """
    if not 0 <= int(n_known) <= torch.as_tensor(centroids).size(0):
        raise ValueError("n_known is outside the centroid table.")
    if not 0.0 <= float(centroid_ema) < 1.0:
        raise ValueError("centroid_ema must be in [0, 1).")
    if float(numerical_tolerance) < 0.0:
        raise ValueError("numerical_tolerance must be non-negative.")

    features = _normalize_rows(features)
    original = _normalize_rows(centroids)
    responsibilities = torch.as_tensor(
        responsibilities, dtype=torch.float32
    ).detach().cpu()
    if responsibilities.shape != (features.size(0), original.size(0)):
        raise ValueError("Responsibilities must have shape [samples, centroids].")
    if not torch.isfinite(responsibilities).all() or bool(
        (responsibilities < 0).any()
    ):
        raise ValueError("Responsibilities must be finite and non-negative.")

    n_known = int(n_known)
    before = float(
        fixed_responsibility_distortion(features, responsibilities, original)
    )
    candidate = original.clone()
    unknown_weights = responsibilities[:, n_known:]
    masses = unknown_weights.sum(dim=0)
    weighted_sums = unknown_weights.T @ features
    valid = (masses > 1e-8) & (weighted_sums.norm(dim=1) > 1e-8)
    if valid.any():
        means = F.normalize(
            weighted_sums[valid] / masses[valid].unsqueeze(1), dim=1
        )
        old = original[n_known:][valid]
        candidate_unknown = candidate[n_known:].clone()
        candidate_unknown[valid] = F.normalize(
            float(centroid_ema) * old + (1.0 - float(centroid_ema)) * means,
            dim=1,
        )
        candidate[n_known:] = candidate_unknown

    candidate_finite = bool(torch.isfinite(candidate).all())
    candidate_distortion = (
        float(fixed_responsibility_distortion(features, responsibilities, candidate))
        if candidate_finite
        else float("nan")
    )
    allowed = before + float(numerical_tolerance) * max(1.0, abs(before))
    before_finite = bool(torch.isfinite(torch.tensor(before)))
    valid_candidate = (
        before_finite and candidate_finite and candidate_distortion <= allowed
    )
    invalid_reason = None
    if not before_finite:
        invalid_reason = "non_finite_fixed_q_distortion"
    elif not candidate_finite:
        invalid_reason = "non_finite_centroid_candidate"
    elif candidate_distortion > allowed:
        invalid_reason = "fixed_q_distortion_increase"
    committed = candidate if valid_candidate else original

    moved = 1.0 - F.cosine_similarity(
        original[n_known:][valid], candidate[n_known:][valid], dim=1
    )
    diagnostics_before = unknown_distance_diagnostics(original[n_known:])
    diagnostics_candidate = unknown_distance_diagnostics(candidate[n_known:])
    return committed, {
        "valid": bool(valid_candidate),
        "invalid_reason": invalid_reason,
        "centroid_ema": float(centroid_ema),
        "candidate_shift": float(moved.mean().item()) if moved.numel() else 0.0,
        "updated_rows": [
            int(row) for row in torch.nonzero(valid, as_tuple=False).squeeze(1).tolist()
        ],
        "zero_mass_rows": [
            int(row)
            for row in torch.nonzero(~valid, as_tuple=False).squeeze(1).tolist()
        ],
        "distortion_before": before,
        "distortion_candidate": candidate_distortion,
        "distortion_after": candidate_distortion if valid_candidate else before,
        "min_nn_distance_before": diagnostics_before["min_nn_distance"],
        "min_nn_distance_candidate": diagnostics_candidate["min_nn_distance"],
        "min_nn_distance_after": (
            diagnostics_candidate["min_nn_distance"]
            if valid_candidate
            else diagnostics_before["min_nn_distance"]
        ),
    }


def reseed_unknown_rows(
    features,
    responsibilities,
    centroids,
    n_known,
    unknown_rows,
    *,
    max_relative_distortion=0.01,
    max_candidates_per_row=64,
):
    """Mechanically reseed exactly the rows selected by the controller.

    Distances and residuals rank deterministic canonical-feature candidates.
    The only acceptance checks are finiteness and a fixed-responsibility
    distortion cap. This executor owns no occupancy policy or patience state.
    """
    features = _normalize_rows(features)
    responsibilities = torch.as_tensor(
        responsibilities, dtype=torch.float32
    ).detach().cpu()
    centroids = _normalize_rows(centroids).clone()
    if responsibilities.shape != (features.size(0), centroids.size(0)):
        raise ValueError("Responsibilities must align with features and centroids.")
    unknown = centroids[int(n_known) :]
    requested = sorted({int(row) for row in unknown_rows})
    if any(row < 0 or row >= unknown.size(0) for row in requested):
        raise IndexError("A requested unknown row is outside the centroid table.")
    if float(max_relative_distortion) < 0.0:
        raise ValueError("max_relative_distortion must be non-negative.")
    if int(max_candidates_per_row) <= 0:
        raise ValueError("max_candidates_per_row must be positive.")

    base_distortion = float(
        fixed_responsibility_distortion(features, responsibilities, centroids)
    )
    limit = base_distortion * (1.0 + float(max_relative_distortion)) + 1e-7
    masses = responsibilities[:, int(n_known) :].sum(dim=0)
    unknown_probability = responsibilities[:, int(n_known) :].sum(dim=1)
    if float(unknown_probability.max().item()) <= 1e-8:
        unknown_probability = torch.ones_like(unknown_probability)

    used_samples = set()
    reseeded = []
    rejected = []
    for row in sorted(requested, key=lambda index: (float(masses[index]), index)):
        retained = [index for index in range(unknown.size(0)) if index != row]
        known_distance = (
            (2.0 - 2.0 * features @ centroids[: int(n_known)].T)
            .clamp_min(0.0)
            .min(dim=1)
            .values
            if int(n_known) > 0
            else torch.ones(features.size(0))
        )
        retained_distance = (
            (2.0 - 2.0 * features @ unknown[retained].T)
            .clamp_min(0.0)
            .min(dim=1)
            .values
            if retained
            else torch.ones(features.size(0))
        )
        residual = (
            2.0 - 2.0 * features @ centroids[int(n_known) + row]
        ).clamp_min(0.0)
        candidate_residual_score = (
            unknown_probability * known_distance * retained_distance * residual
        )
        if used_samples:
            candidate_residual_score[list(used_samples)] = -1.0
        order = torch.argsort(candidate_residual_score, descending=True)[
            : int(max_candidates_per_row)
        ]
        last_rejection = None
        for raw_index in order.tolist():
            sample_index = int(raw_index)
            if float(candidate_residual_score[sample_index]) <= 0.0:
                break
            candidate = centroids.clone()
            candidate[int(n_known) + row] = features[sample_index]
            if not torch.isfinite(candidate).all():
                last_rejection = {
                    "unknown_row": row,
                    "reason": "non_finite_candidate",
                    "sample_index": sample_index,
                }
                continue
            distortion = float(
                fixed_responsibility_distortion(
                    features, responsibilities, candidate
                )
            )
            if distortion > limit:
                last_rejection = {
                    "unknown_row": row,
                    "reason": "distortion_limit",
                    "sample_index": sample_index,
                    "candidate_distortion": distortion,
                    "max_distortion": limit,
                }
                continue
            centroids = candidate
            unknown = centroids[int(n_known) :]
            used_samples.add(sample_index)
            reseeded.append(
                {
                    "unknown_row": row,
                    "sample_index": sample_index,
                    "candidate_residual_score": float(
                        candidate_residual_score[sample_index]
                    ),
                }
            )
            break
        else:
            last_rejection = last_rejection or {
                "unknown_row": row,
                "reason": "no_candidate",
            }
        if not any(item["unknown_row"] == row for item in reseeded):
            rejected.append(
                last_rejection
                or {"unknown_row": row, "reason": "no_candidate"}
            )

    return centroids, {
        "reseeded": reseeded,
        "reseed_rejected": rejected,
        "distortion_before": base_distortion,
        "distortion_after": float(
            fixed_responsibility_distortion(features, responsibilities, centroids)
        ),
        **unknown_distance_diagnostics(centroids[int(n_known) :]),
    }
