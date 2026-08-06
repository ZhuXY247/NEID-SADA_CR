"""Clean semantic-neighbor edges for Stage-3 multi-positive training.

The graph is mined only from clean representations and is shared by every
augmentation strategy.  An augmentation method only supplies student views;
it never decides whether two samples are neighbors and never transfers q from
one sample to another.  In particular, SADA remains a semantic-preserving data
augmentation method rather than a clustering controller.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class SemanticPairTable:
    partner_indices: torch.Tensor
    weights: torch.Tensor
    valid_pairs: int
    cross_micro_pairs: int
    mean_weight: float
    mined_samples: int


@torch.no_grad()
def build_reciprocal_semantic_pairs(
    features,
    assignments,
    labels,
    novelty,
    reliability,
    n_known,
    *,
    neighbor_k=10,
    chunk_size=256,
    min_novelty=0.5,
    min_feature_similarity=0.5,
    min_assignment_similarity=0.3,
    balance_clip=(0.5, 2.0),
    max_samples=8192,
    selection_round=0,
    compute_device=None,
):
    """Mine one reliability-weighted reciprocal neighbor per eligible row.

    Candidate edges come from clean-feature reciprocal kNN.  Conditional
    unknown-assignment similarity removes obvious semantic conflicts while
    still allowing two different micro-prototypes to become a positive pair.
    The latter is the clean semantic bridge; the configured augmentation
    strategy only supplies views for both endpoints in the later four-view
    positive-alignment objective. Inverse-sqrt micro occupancy balances loss
    contribution; it never changes discovered group mass or limits prototypes
    per group.
    """

    features = torch.as_tensor(features, dtype=torch.float32).detach().cpu()
    assignments = torch.as_tensor(assignments, dtype=torch.float32).detach().cpu()
    labels = torch.as_tensor(labels, dtype=torch.long).detach().cpu().reshape(-1)
    novelty = torch.as_tensor(novelty, dtype=torch.float32).detach().cpu().reshape(-1)
    reliability = (
        torch.as_tensor(reliability, dtype=torch.float32).detach().cpu().reshape(-1)
    )
    total = int(features.size(0))
    if features.ndim != 2 or assignments.ndim != 2:
        raise ValueError("features and assignments must be matrices.")
    if assignments.size(0) != total:
        raise ValueError("assignments must align with features.")
    if labels.numel() != total or novelty.numel() != total or reliability.numel() != total:
        raise ValueError("pair metadata must align with features.")
    n_known = int(n_known)
    if not 0 <= n_known < assignments.size(1):
        raise ValueError("n_known must leave an unknown assignment branch.")
    if int(neighbor_k) <= 0 or int(chunk_size) <= 0:
        raise ValueError("neighbor_k and chunk_size must be positive.")
    if int(max_samples) <= 1:
        raise ValueError("max_samples must be greater than one.")
    if not 0.0 <= float(min_novelty) <= 1.0:
        raise ValueError("min_novelty must be in [0, 1].")
    if not -1.0 <= float(min_feature_similarity) <= 1.0:
        raise ValueError("min_feature_similarity must be in [-1, 1].")
    if not 0.0 <= float(min_assignment_similarity) <= 1.0:
        raise ValueError("min_assignment_similarity must be in [0, 1].")
    clip_low, clip_high = (float(balance_clip[0]), float(balance_clip[1]))
    if clip_low <= 0.0 or clip_high < clip_low:
        raise ValueError("balance_clip must contain positive ordered bounds.")

    unknown = assignments[:, n_known:]
    branch_mass = unknown.sum(dim=1)
    eligible = (
        labels.lt(0)
        & branch_mass.gt(1e-8)
        & novelty.ge(float(min_novelty))
        & reliability.gt(0.0)
    )
    eligible_indices = torch.nonzero(eligible, as_tuple=False).squeeze(1)
    partners = torch.full((total,), -1, dtype=torch.long)
    pair_weights = torch.zeros(total, dtype=torch.float32)
    if eligible_indices.numel() <= 1:
        return SemanticPairTable(partners, pair_weights, 0, 0, 0.0, 0)

    conditional = unknown / branch_mass.unsqueeze(1).clamp_min(1e-12)
    conditional = F.normalize(conditional, dim=1)
    clean = F.normalize(features, dim=1)
    hard_micro = unknown.argmax(dim=1)
    if eligible_indices.numel() > int(max_samples):
        # Exact reciprocal kNN is quadratic. Mine a rotating, micro-balanced
        # subset so head modes cannot consume the entire compute budget and
        # tail modes remain represented. Rotation exposes different head
        # samples at later refreshes without changing empirical cluster mass.
        selected_mask = torch.zeros(total, dtype=torch.bool)
        micro_count = int(unknown.size(1))
        quota = max(1, int(max_samples) // max(micro_count, 1))
        round_index = max(0, int(selection_round))
        for micro_id in range(micro_count):
            members = eligible_indices[
                hard_micro[eligible_indices].eq(micro_id)
            ]
            if members.numel() <= quota:
                selected_mask[members] = True
                continue
            start = (round_index * quota) % int(members.numel())
            positions = (
                torch.arange(quota, dtype=torch.long) + start
            ) % int(members.numel())
            selected_mask[members[positions]] = True
        selected = torch.nonzero(selected_mask, as_tuple=False).squeeze(1)
        remaining = int(max_samples) - int(selected.numel())
        if remaining > 0:
            unselected = eligible_indices[~selected_mask[eligible_indices]]
            if unselected.numel() > 0:
                start = (round_index * remaining) % int(unselected.numel())
                positions = (
                    torch.arange(
                        min(remaining, int(unselected.numel())), dtype=torch.long
                    )
                    + start
                ) % int(unselected.numel())
                selected_mask[unselected[positions]] = True
        eligible_indices = torch.nonzero(
            selected_mask, as_tuple=False
        ).squeeze(1)[: int(max_samples)]
    if compute_device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(compute_device)
    eligible_features = clean[eligible_indices].to(device)
    count = int(eligible_indices.numel())
    k = min(max(1, int(neighbor_k)), count - 1)
    neighbor_rows = torch.full((count, k), -1, dtype=torch.long)
    neighbor_sims = torch.full((count, k), -1.0, dtype=torch.float32)
    for start in range(0, count, int(chunk_size)):
        stop = min(start + int(chunk_size), count)
        similarities = torch.matmul(
            eligible_features[start:stop], eligible_features.T
        )
        local_rows = torch.arange(stop - start, device=device)
        similarities[local_rows, torch.arange(start, stop, device=device)] = -float(
            "inf"
        )
        values, positions = similarities.topk(k=k, dim=1)
        neighbor_rows[start:stop] = positions.cpu()
        neighbor_sims[start:stop] = values.float().cpu()

    neighbor_sets = [set(row.tolist()) for row in neighbor_rows]
    micro_mass = torch.bincount(
        hard_micro[eligible], weights=novelty[eligible], minlength=unknown.size(1)
    ).float()
    positive_mass = micro_mass[micro_mass > 0]
    reference_mass = (
        positive_mass.mean() if positive_mass.numel() else micro_mass.new_tensor(1.0)
    ).clamp_min(1e-8)
    balance = torch.sqrt(
        reference_mass / micro_mass[hard_micro].clamp_min(1e-8)
    ).clamp(clip_low, clip_high)

    cross_micro = 0
    for local_index in range(count):
        global_index = int(eligible_indices[local_index])
        best = None
        for rank, neighbor_local in enumerate(neighbor_rows[local_index].tolist()):
            if neighbor_local < 0 or local_index not in neighbor_sets[neighbor_local]:
                continue
            feature_similarity = float(neighbor_sims[local_index, rank])
            if feature_similarity < float(min_feature_similarity):
                continue
            neighbor_global = int(eligible_indices[neighbor_local])
            assignment_similarity = float(
                torch.dot(conditional[global_index], conditional[neighbor_global])
            )
            if assignment_similarity < float(min_assignment_similarity):
                continue
            confidence = float(
                torch.sqrt(
                    reliability[global_index].clamp_min(0.0)
                    * reliability[neighbor_global].clamp_min(0.0)
                )
            )
            evidence = (
                max(feature_similarity, 0.0)
                * max(assignment_similarity, 0.0)
                * confidence
                * float(balance[global_index])
            )
            if best is None or evidence > best[0]:
                best = (evidence, neighbor_global)
        if best is None or best[0] <= 0.0:
            continue
        pair_weights[global_index] = min(float(best[0]), 2.0)
        partners[global_index] = int(best[1])
        if hard_micro[global_index] != hard_micro[int(best[1])]:
            cross_micro += 1

    valid = partners.ge(0)
    valid_count = int(valid.sum().item())
    mean_weight = float(pair_weights[valid].mean().item()) if valid_count else 0.0
    return SemanticPairTable(
        partner_indices=partners,
        weights=pair_weights,
        valid_pairs=valid_count,
        cross_micro_pairs=int(cross_micro),
        mean_weight=mean_weight,
        mined_samples=count,
    )
