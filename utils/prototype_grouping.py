"""Logical grouping for over-complete Stage-3 unknown centroids.

The centroid table remains fixed-size and every row keeps its own EMA update.
Grouping only learns a logical partition.  Irreversible merges are driven by
soft evidence between the current logical groups, never by one maximal micro
edge.
"""

from dataclasses import dataclass

import torch


def canonicalize_group_ids(group_ids):
    """Map arbitrary non-negative group ids to stable contiguous ids."""
    values = torch.as_tensor(group_ids, dtype=torch.long).detach().cpu()
    if values.ndim != 1 or values.numel() == 0:
        raise ValueError("group_ids must be a non-empty one-dimensional tensor.")
    if bool((values < 0).any()):
        raise ValueError("group_ids must be non-negative.")
    mapping = {}
    canonical = torch.empty_like(values)
    for row, value in enumerate(values.tolist()):
        value = int(value)
        if value not in mapping:
            mapping[value] = len(mapping)
        canonical[row] = mapping[value]
    return canonical


def same_partition(left, right):
    """Return whether two group-id vectors encode the same partition."""
    left = canonicalize_group_ids(left)
    right = canonicalize_group_ids(right)
    if left.shape != right.shape:
        return False
    return bool(
        torch.equal(
            left[:, None] == left[None, :],
            right[:, None] == right[None, :],
        )
    )


def aggregate_group_probabilities(probabilities, unknown_group_ids, n_known):
    """Sum micro probabilities into singleton-known plus unknown groups."""
    probabilities = torch.as_tensor(probabilities)
    if probabilities.ndim != 2:
        raise ValueError("probabilities must have shape [samples, prototypes].")
    n_known = int(n_known)
    if not 0 <= n_known < probabilities.size(1):
        raise ValueError("n_known must leave at least one unknown prototype.")
    unknown_group_ids = canonicalize_group_ids(unknown_group_ids).to(
        probabilities.device
    )
    n_unknown = probabilities.size(1) - n_known
    if unknown_group_ids.numel() != n_unknown:
        raise ValueError("unknown_group_ids is not aligned with prototype rows.")
    n_unknown_groups = int(unknown_group_ids.max().item()) + 1
    output = probabilities.new_zeros(
        probabilities.size(0), n_known + n_unknown_groups
    )
    if n_known:
        output[:, :n_known] = probabilities[:, :n_known]
    target = (
        unknown_group_ids.unsqueeze(0).expand(probabilities.size(0), -1)
        + n_known
    )
    output.scatter_add_(1, target, probabilities[:, n_known:])
    return output


def _current_group_keys(group_ids):
    """Return stable group identities expressed by their micro row members."""
    group_ids = canonicalize_group_ids(group_ids)
    return tuple(
        tuple(
            int(row)
            for row in torch.nonzero(group_ids == group, as_tuple=False)
            .squeeze(1)
            .tolist()
        )
        for group in range(int(group_ids.max().item()) + 1)
    )


def _ordered_group_pair(left_key, right_key):
    left_key = tuple(int(value) for value in left_key)
    right_key = tuple(int(value) for value in right_key)
    return (
        (left_key, right_key)
        if left_key < right_key
        else (right_key, left_key)
    )


@dataclass
class GroupAffinityComponents:
    """Soft representing-sample evidence at logical-group level."""

    affinity: torch.Tensor
    overlap: torch.Tensor
    weighted_jaccard: torch.Tensor
    common: torch.Tensor
    support: torch.Tensor
    group_keys: tuple


def _affinity_from_common_support(common, support, overlap_weight):
    union = support[:, None] + support[None, :] - common
    weighted_jaccard = torch.where(
        union > 1e-12, common / union.clamp_min(1e-12), 0.0
    )
    smaller_support = torch.minimum(support[:, None], support[None, :])
    overlap = torch.where(
        smaller_support > 1e-12,
        common / smaller_support.clamp_min(1e-12),
        0.0,
    )
    affinity = (
        float(overlap_weight) * overlap
        + (1.0 - float(overlap_weight)) * weighted_jaccard
    ).clamp(0.0, 1.0)
    affinity.fill_diagonal_(0.0)
    overlap.fill_diagonal_(0.0)
    weighted_jaccard.fill_diagonal_(0.0)
    common.fill_diagonal_(0.0)
    return affinity, overlap, weighted_jaccard


def group_assignment_affinity_components(
    assignments,
    novelty,
    reliability,
    n_known,
    group_ids,
    *,
    min_novelty=0.5,
    overlap_weight=0.7,
):
    """Build soft assignment affinity directly between logical groups.

    Unknown probabilities are aggregated by the current partition first.  A
    sample contributes ``min(q_g, q_h)`` rather than a binary top-k vote.  The
    existing reliability is normalized conditional confidence, so ambiguous
    high-entropy rows are already downweighted without another controller.
    """
    assignments = torch.as_tensor(assignments, dtype=torch.float32).detach().cpu()
    novelty = torch.as_tensor(novelty, dtype=torch.float32).detach().cpu()
    reliability = torch.as_tensor(reliability, dtype=torch.float32).detach().cpu()
    group_ids = canonicalize_group_ids(group_ids)
    n_known = int(n_known)
    if assignments.ndim != 2 or assignments.size(0) == 0:
        raise ValueError("assignments must be a non-empty probability matrix.")
    if novelty.shape != (assignments.size(0),) or reliability.shape != novelty.shape:
        raise ValueError("novelty and reliability must align with assignment rows.")
    if not 0 <= n_known < assignments.size(1):
        raise ValueError("n_known must leave at least one unknown prototype.")
    if group_ids.numel() != assignments.size(1) - n_known:
        raise ValueError("group_ids must align with unknown prototype rows.")
    if not torch.isfinite(assignments).all() or bool((assignments < 0).any()):
        raise ValueError("assignments must be finite and non-negative.")
    if not torch.isfinite(novelty).all() or not torch.isfinite(reliability).all():
        raise ValueError("novelty and reliability must be finite.")
    if not 0.0 <= float(min_novelty) <= 1.0:
        raise ValueError("min_novelty must be in [0, 1].")
    if not 0.0 <= float(overlap_weight) <= 1.0:
        raise ValueError("overlap_weight must be in [0, 1].")

    unknown = assignments[:, n_known:]
    branch_mass = unknown.sum(dim=1, keepdim=True)
    conditional = unknown / branch_mass.clamp_min(1e-12)
    group_count = int(group_ids.max().item()) + 1
    group_probabilities = conditional.new_zeros(
        conditional.size(0), group_count
    )
    group_probabilities.scatter_add_(
        1,
        group_ids.unsqueeze(0).expand(conditional.size(0), -1),
        conditional,
    )
    valid_unknown_branch = branch_mass.squeeze(1) > 1e-12
    weights = novelty.clamp(0.0, 1.0) * reliability.clamp_min(0.0)
    weights = torch.where(
        (novelty >= float(min_novelty)) & valid_unknown_branch,
        weights,
        torch.zeros_like(weights),
    )
    support = (weights.unsqueeze(1) * group_probabilities).sum(dim=0)
    common = torch.zeros(group_count, group_count, dtype=torch.float32)
    for left in range(group_count):
        for right in range(left + 1, group_count):
            value = torch.sum(
                weights
                * torch.minimum(
                    group_probabilities[:, left],
                    group_probabilities[:, right],
                )
            )
            common[left, right] = value
            common[right, left] = value
    affinity, overlap, weighted_jaccard = _affinity_from_common_support(
        common, support, overlap_weight
    )
    return GroupAffinityComponents(
        affinity=affinity,
        overlap=overlap,
        weighted_jaccard=weighted_jaccard,
        common=common,
        support=support,
        group_keys=_current_group_keys(group_ids),
    )


def assignment_affinity_components(
    assignments,
    novelty,
    reliability,
    n_known,
    *,
    topk=None,
    min_novelty=0.5,
    min_relative_assignment=None,
    overlap_weight=0.7,
):
    """Compatibility diagnostic: treat every micro row as a singleton group."""
    del topk, min_relative_assignment
    assignments = torch.as_tensor(assignments)
    group_ids = torch.arange(assignments.size(1) - int(n_known))
    return group_assignment_affinity_components(
        assignments,
        novelty,
        reliability,
        n_known,
        group_ids,
        min_novelty=min_novelty,
        overlap_weight=overlap_weight,
    )


def weighted_representing_instance_affinity(
    assignments,
    novelty,
    reliability,
    n_known,
    **kwargs,
):
    """Compatibility tuple for external diagnostics using singleton groups."""
    components = assignment_affinity_components(
        assignments,
        novelty,
        reliability,
        n_known,
        **kwargs,
    )
    return components.affinity, components.common, components.support


def semantic_pair_group_affinity(
    partner_indices,
    pair_weights,
    assignments,
    n_known,
    group_ids,
    *,
    overlap_weight=0.7,
):
    """Aggregate existing strongest reciprocal clean pairs by logical group."""
    assignments = torch.as_tensor(assignments, dtype=torch.float32).detach().cpu()
    partners = torch.as_tensor(partner_indices, dtype=torch.long).detach().cpu()
    weights = torch.as_tensor(pair_weights, dtype=torch.float32).detach().cpu()
    group_ids = canonicalize_group_ids(group_ids)
    n_known = int(n_known)
    if assignments.ndim != 2 or assignments.size(0) == 0:
        raise ValueError("assignments must be a non-empty probability matrix.")
    if partners.shape != (assignments.size(0),) or weights.shape != partners.shape:
        raise ValueError("Semantic pair rows must align with assignments.")
    if group_ids.numel() != assignments.size(1) - n_known:
        raise ValueError("group_ids must align with unknown prototype rows.")
    if not 0.0 <= float(overlap_weight) <= 1.0:
        raise ValueError("overlap_weight must be in [0, 1].")

    unknown = assignments[:, n_known:]
    branch_mass = unknown.sum(dim=1)
    hard_group = group_ids[unknown.argmax(dim=1)]
    group_count = int(group_ids.max().item()) + 1
    common = torch.zeros(group_count, group_count, dtype=torch.float32)
    support = torch.zeros(group_count, dtype=torch.float32)
    unique_pairs = {}
    total = int(assignments.size(0))
    anchors = torch.nonzero(
        (partners >= 0) & (partners < total) & (weights > 0),
        as_tuple=False,
    ).squeeze(1)
    for anchor in anchors.tolist():
        partner = int(partners[anchor])
        if partner == anchor:
            continue
        if branch_mass[anchor] <= 1e-12 or branch_mass[partner] <= 1e-12:
            continue
        key = (min(anchor, partner), max(anchor, partner))
        unique_pairs[key] = max(
            unique_pairs.get(key, 0.0), min(float(weights[anchor]), 1.0)
        )
    cross_group_pairs = 0
    for (left, right), weight in unique_pairs.items():
        left_group = int(hard_group[left])
        right_group = int(hard_group[right])
        support[left_group] += weight
        support[right_group] += weight
        if left_group == right_group:
            continue
        common[left_group, right_group] += weight
        common[right_group, left_group] += weight
        cross_group_pairs += 1
    affinity, overlap, weighted_jaccard = _affinity_from_common_support(
        common, support, overlap_weight
    )
    return (
        GroupAffinityComponents(
            affinity=affinity,
            overlap=overlap,
            weighted_jaccard=weighted_jaccard,
            common=common,
            support=support,
            group_keys=_current_group_keys(group_ids),
        ),
        len(unique_pairs),
        int(cross_group_pairs),
    )


def semantic_pair_micro_affinity(
    partner_indices,
    pair_weights,
    assignments,
    n_known,
    *,
    overlap_weight=0.7,
):
    """Compatibility diagnostic using singleton logical groups."""
    assignments = torch.as_tensor(assignments)
    group_ids = torch.arange(assignments.size(1) - int(n_known))
    components, unique_pairs, cross_pairs = semantic_pair_group_affinity(
        partner_indices,
        pair_weights,
        assignments,
        n_known,
        group_ids,
        overlap_weight=overlap_weight,
    )
    return (
        components.affinity,
        components.common,
        components.support,
        unique_pairs,
        cross_pairs,
    )


@dataclass
class ReciprocalGroupCandidate:
    left: int
    right: int
    score: float
    left_margin: float
    right_margin: float


def reciprocal_best_group_candidates(
    affinity,
    common,
    *,
    merge_threshold=0.5,
    min_common_mass=2.0,
):
    """Return reciprocal-best pairs and their scale-free runner-up margins."""
    affinity = torch.as_tensor(affinity, dtype=torch.float32).detach().cpu()
    common = torch.as_tensor(common, dtype=torch.float32).detach().cpu()
    if affinity.ndim != 2 or affinity.shape != common.shape:
        raise ValueError("affinity and common must be equal square matrices.")
    if affinity.size(0) != affinity.size(1):
        raise ValueError("affinity must be square.")
    count = int(affinity.size(0))
    possible = common >= float(min_common_mass)
    possible.fill_diagonal_(False)
    best_partner = torch.full((count,), -1, dtype=torch.long)
    relative_margin = torch.zeros(count, dtype=torch.float32)
    for group in range(count):
        partners = torch.nonzero(possible[group], as_tuple=False).squeeze(1)
        if partners.numel() == 0:
            continue
        scores = affinity[group, partners]
        order = torch.argsort(scores, descending=True)
        best = int(partners[order[0]])
        best_score = float(affinity[group, best])
        if best_score < float(merge_threshold):
            continue
        second_score = float(scores[order[1]]) if order.numel() > 1 else 0.0
        best_partner[group] = best
        relative_margin[group] = max(
            0.0, (best_score - second_score) / max(best_score, 1e-12)
        )
    candidates = []
    for left in range(count):
        right = int(best_partner[left])
        if right < 0 or left >= right:
            continue
        if int(best_partner[right]) != left:
            continue
        candidates.append(
            ReciprocalGroupCandidate(
                left=left,
                right=right,
                score=float(affinity[left, right]),
                left_margin=float(relative_margin[left]),
                right_margin=float(relative_margin[right]),
            )
        )
    return tuple(candidates)


def connected_component_group_ids(adjacency):
    """Return deterministic connected-component ids for a symmetric graph."""
    adjacency = torch.as_tensor(adjacency, dtype=torch.bool).detach().cpu()
    if adjacency.ndim != 2 or adjacency.size(0) != adjacency.size(1):
        raise ValueError("adjacency must be a square matrix.")
    adjacency = adjacency | adjacency.T
    adjacency.fill_diagonal_(True)
    group_ids = torch.full((adjacency.size(0),), -1, dtype=torch.long)
    group = 0
    for start in range(adjacency.size(0)):
        if group_ids[start] >= 0:
            continue
        stack = [start]
        group_ids[start] = group
        while stack:
            node = stack.pop()
            neighbors = torch.nonzero(adjacency[node], as_tuple=False).squeeze(1)
            for neighbor in neighbors.tolist():
                if group_ids[neighbor] < 0:
                    group_ids[neighbor] = group
                    stack.append(int(neighbor))
        group += 1
    return group_ids


@dataclass
class PrototypeGroupingUpdate:
    group_ids: torch.Tensor
    group_count: int
    changed: bool
    frozen: bool
    stable_epochs: int
    active_edges: int
    max_affinity: float
    mean_affinity: float
    assignment_overlap_max: float
    assignment_overlap_mean: float
    assignment_jaccard_max: float
    assignment_jaccard_mean: float
    assignment_candidate_edges: int
    assignment_proposed_edges: int
    assignment_accepted_edges: int
    assignment_proposed_micro_pairs: tuple
    assignment_accepted_micro_pairs: tuple
    assignment_proposed_group_pairs: tuple
    assignment_accepted_group_pairs: tuple
    assignment_accepted_evidence: tuple
    assignment_decisions: tuple
    support: tuple
    semantic_refreshed: bool
    semantic_refresh_count: int
    semantic_unique_pairs: int
    semantic_cross_micro_pairs: int
    semantic_candidate_edges: int
    semantic_proposed_edges: int
    semantic_accepted_edges: int
    semantic_proposed_micro_pairs: tuple
    semantic_accepted_micro_pairs: tuple
    semantic_proposed_group_pairs: tuple
    semantic_accepted_group_pairs: tuple
    semantic_max_affinity: float
    semantic_mean_affinity: float
    semantic_support: tuple
    merge_provenance: tuple
    accepted_group_max_degree: int


class PrototypeGroupingState:
    """Cross-epoch, label-free grouping state for unknown micro prototypes."""

    def __init__(self, num_unknown):
        num_unknown = int(num_unknown)
        if num_unknown <= 0:
            raise ValueError("num_unknown must be positive.")
        self.num_unknown = num_unknown
        self.group_ids = torch.arange(num_unknown, dtype=torch.long)
        self.preference_streak = {}
        self.semantic_evidence = {}
        self.semantic_support = {}
        self.semantic_refresh_count = 0
        self.stable_epochs = 0
        self.frozen = False

    @staticmethod
    def _off_diagonal_stats(matrix):
        matrix = torch.as_tensor(matrix, dtype=torch.float32)
        if matrix.size(0) <= 1:
            return 0.0, 0.0
        values = matrix[~torch.eye(matrix.size(0), dtype=torch.bool)]
        return float(values.mean().item()), float(values.max().item())

    def _semantic_matrices(self, group_keys):
        count = len(group_keys)
        affinity = torch.zeros(count, count, dtype=torch.float32)
        common = torch.zeros(count, count, dtype=torch.float32)
        support = torch.zeros(count, dtype=torch.float32)
        for group, key in enumerate(group_keys):
            support[group] = float(self.semantic_support.get(tuple(key), 0.0))
        for left in range(count):
            for right in range(left + 1, count):
                pair = _ordered_group_pair(group_keys[left], group_keys[right])
                score, mass = self.semantic_evidence.get(pair, (0.0, 0.0))
                affinity[left, right] = affinity[right, left] = float(score)
                common[left, right] = common[right, left] = float(mass)
        return affinity, common, support

    def step(
        self,
        assignments,
        novelty,
        reliability,
        n_known,
        epoch,
        *,
        enabled=True,
        min_novelty=0.5,
        assignment_overlap_weight=0.7,
        semantic_overlap_weight=0.7,
        merge_threshold=0.5,
        min_common_mass=2.0,
        min_relative_margin=0.1,
        preference_patience=2,
        warmup_epochs=3,
        freeze_epoch=0,
        stability_patience=3,
        freeze_on_stability=False,
        semantic_partner_indices=None,
        semantic_pair_weights=None,
        semantic_refreshed=False,
        semantic_enabled=True,
        semantic_confirm_threshold=0.1,
        semantic_min_common_mass=2.0,
        semantic_shadow_mode=False,
    ):
        if not 0.0 <= float(min_relative_margin) <= 1.0:
            raise ValueError("min_relative_margin must be in [0, 1].")
        if int(preference_patience) <= 0 or int(stability_patience) <= 0:
            raise ValueError("grouping patience values must be positive.")
        if not 0.0 <= float(semantic_confirm_threshold) <= 1.0:
            raise ValueError("semantic_confirm_threshold must be in [0, 1].")
        if float(semantic_min_common_mass) < 0.0:
            raise ValueError("semantic_min_common_mass must be non-negative.")

        previous = canonicalize_group_ids(self.group_ids)
        assignment = group_assignment_affinity_components(
            assignments,
            novelty,
            reliability,
            n_known,
            previous,
            min_novelty=min_novelty,
            overlap_weight=assignment_overlap_weight,
        )
        group_keys = assignment.group_keys
        semantic_unique_pairs = 0
        semantic_cross_pairs = 0
        if bool(semantic_enabled) and bool(semantic_refreshed):
            if (
                semantic_partner_indices is None
                or semantic_pair_weights is None
            ):
                raise ValueError(
                    "Fresh semantic evidence requires partners and weights."
                )
            semantic, semantic_unique_pairs, semantic_cross_pairs = (
                semantic_pair_group_affinity(
                    semantic_partner_indices,
                    semantic_pair_weights,
                    assignments,
                    n_known,
                    previous,
                    overlap_weight=semantic_overlap_weight,
                )
            )
            self.semantic_evidence = {}
            self.semantic_support = {
                tuple(key): float(semantic.support[index])
                for index, key in enumerate(group_keys)
            }
            for left in range(len(group_keys)):
                for right in range(left + 1, len(group_keys)):
                    pair = _ordered_group_pair(
                        group_keys[left], group_keys[right]
                    )
                    self.semantic_evidence[pair] = (
                        float(semantic.affinity[left, right]),
                        float(semantic.common[left, right]),
                    )
        if bool(semantic_enabled) and bool(semantic_refreshed):
            self.semantic_refresh_count += 1

        semantic_affinity, semantic_common, semantic_support = (
            self._semantic_matrices(group_keys)
        )
        semantic_ready = (
            (semantic_affinity >= float(semantic_confirm_threshold))
            & (semantic_common >= float(semantic_min_common_mass))
        )
        semantic_ready.fill_diagonal_(False)
        semantic_best = torch.full(
            (len(group_keys),), -1, dtype=torch.long
        )
        for group in range(len(group_keys)):
            partners = torch.nonzero(
                semantic_ready[group], as_tuple=False
            ).squeeze(1)
            if partners.numel() > 0:
                scores = semantic_affinity[group, partners]
                semantic_best[group] = int(partners[int(scores.argmax())])

        candidates = reciprocal_best_group_candidates(
            assignment.affinity,
            assignment.common,
            merge_threshold=merge_threshold,
            min_common_mass=min_common_mass,
        )
        decisions = []
        proposed = []
        new_streak = {}
        for candidate in candidates:
            left = candidate.left
            right = candidate.right
            pair_key = _ordered_group_pair(group_keys[left], group_keys[right])
            strong_assignment = (
                candidate.left_margin >= float(min_relative_margin)
                and candidate.right_margin >= float(min_relative_margin)
            )
            semantic_agrees = (
                int(semantic_best[left]) == right
                and int(semantic_best[right]) == left
            )
            semantic_conflicts = (
                (int(semantic_best[left]) >= 0 and int(semantic_best[left]) != right)
                or (
                    int(semantic_best[right]) >= 0
                    and int(semantic_best[right]) != left
                )
            )
            if not bool(semantic_enabled):
                semantic_state = "missing"
            elif semantic_conflicts:
                semantic_state = "conflict"
            elif semantic_agrees:
                semantic_state = "agree"
            else:
                semantic_state = "missing"
            if bool(semantic_shadow_mode):
                eligible = strong_assignment
            elif semantic_state == "conflict":
                eligible = False
            elif semantic_state == "agree":
                eligible = True
            else:
                eligible = strong_assignment
            streak = 0
            if eligible:
                streak = int(self.preference_streak.get(pair_key, 0)) + 1
                new_streak[pair_key] = streak
                proposed.append((candidate, pair_key, semantic_state, streak))
            decisions.append(
                {
                    "left_group": tuple(group_keys[left]),
                    "right_group": tuple(group_keys[right]),
                    "affinity": float(candidate.score),
                    "overlap": float(assignment.overlap[left, right]),
                    "jaccard": float(
                        assignment.weighted_jaccard[left, right]
                    ),
                    "common": float(assignment.common[left, right]),
                    "left_margin": float(candidate.left_margin),
                    "right_margin": float(candidate.right_margin),
                    "semantic_affinity": float(
                        semantic_affinity[left, right]
                    ),
                    "semantic_common": float(semantic_common[left, right]),
                    "semantic_state": semantic_state,
                    "streak": int(streak),
                    "decision": (
                        "merge"
                        if eligible and streak >= int(preference_patience)
                        else "wait"
                        if eligible
                        else "defer"
                    ),
                }
            )
        self.preference_streak = new_streak

        grouping_started = int(epoch) >= int(warmup_epochs)
        accepted = [
            item
            for item in proposed
            if item[3] >= int(preference_patience)
        ]
        if not bool(enabled) or not grouping_started or self.frozen:
            accepted = []

        previous_membership = previous[:, None] == previous[None, :]
        accepted_adjacency = torch.zeros(
            self.num_unknown, self.num_unknown, dtype=torch.bool
        )
        merge_provenance = []
        accepted_evidence = []
        accepted_group_pairs = []
        accepted_micro_pairs = []
        semantic_accepted_group_pairs = []
        semantic_accepted_micro_pairs = []
        for candidate, pair_key, semantic_state, streak in accepted:
            left_key = tuple(group_keys[candidate.left])
            right_key = tuple(group_keys[candidate.right])
            left_micro = int(left_key[0])
            right_micro = int(right_key[0])
            accepted_adjacency[left_micro, right_micro] = True
            accepted_adjacency[right_micro, left_micro] = True
            source = (
                "semantic_confirmed"
                if semantic_state == "agree"
                and (
                    candidate.left_margin < float(min_relative_margin)
                    or candidate.right_margin < float(min_relative_margin)
                )
                else "assignment_strong"
            )
            merge_provenance.append((left_key, right_key, source))
            accepted_group_pairs.append((left_key, right_key))
            accepted_micro_pairs.append((left_micro, right_micro))
            if source == "semantic_confirmed":
                semantic_accepted_group_pairs.append((left_key, right_key))
                semantic_accepted_micro_pairs.append((left_micro, right_micro))
            accepted_evidence.append(
                {
                    "left_group": left_key,
                    "right_group": right_key,
                    "affinity": float(candidate.score),
                    "overlap": float(
                        assignment.overlap[candidate.left, candidate.right]
                    ),
                    "jaccard": float(
                        assignment.weighted_jaccard[
                            candidate.left, candidate.right
                        ]
                    ),
                    "common": float(
                        assignment.common[candidate.left, candidate.right]
                    ),
                    "left_margin": float(candidate.left_margin),
                    "right_margin": float(candidate.right_margin),
                    "semantic_state": semantic_state,
                    "streak": int(streak),
                }
            )

        if accepted:
            candidate_partition = connected_component_group_ids(
                previous_membership | accepted_adjacency
            )
            self.group_ids = canonicalize_group_ids(candidate_partition)
            # A merged group has a new member key.  Only evidence touching
            # changed groups becomes invalid; disjoint waiting pairs keep
            # their genuinely accumulated reciprocal preference.
            touched_keys = {
                tuple(group_keys[candidate.left])
                for candidate, _, _, _ in accepted
            } | {
                tuple(group_keys[candidate.right])
                for candidate, _, _, _ in accepted
            }
            self.preference_streak = {
                pair: streak
                for pair, streak in self.preference_streak.items()
                if pair[0] not in touched_keys and pair[1] not in touched_keys
            }
        else:
            self.group_ids = previous.clone()

        changed = not same_partition(previous, self.group_ids)
        if changed:
            self.stable_epochs = 0
        else:
            self.stable_epochs += 1
        group_count = int(self.group_ids.max().item()) + 1
        stable_merge = (
            group_count < self.num_unknown
            and self.stable_epochs >= int(stability_patience)
        )
        scheduled_freeze = int(freeze_epoch) > 0 and int(epoch) + 1 >= int(
            freeze_epoch
        )
        if (bool(freeze_on_stability) and stable_merge) or scheduled_freeze:
            self.frozen = True

        proposed_group_pairs = tuple(
            (
                tuple(group_keys[item[0].left]),
                tuple(group_keys[item[0].right]),
            )
            for item in proposed
        )
        proposed_micro_pairs = tuple(
            (int(left[0]), int(right[0]))
            for left, right in proposed_group_pairs
        )
        semantic_proposed_group_pairs = tuple(
            (
                tuple(group_keys[item[0].left]),
                tuple(group_keys[item[0].right]),
            )
            for item in proposed
            if item[2] == "agree"
            and (
                item[0].left_margin < float(min_relative_margin)
                or item[0].right_margin < float(min_relative_margin)
            )
        )
        semantic_proposed_micro_pairs = tuple(
            (int(left[0]), int(right[0]))
            for left, right in semantic_proposed_group_pairs
        )
        assignment_mean, assignment_max = self._off_diagonal_stats(
            assignment.affinity
        )
        overlap_mean, overlap_max = self._off_diagonal_stats(
            assignment.overlap
        )
        jaccard_mean, jaccard_max = self._off_diagonal_stats(
            assignment.weighted_jaccard
        )
        semantic_mean, semantic_max = self._off_diagonal_stats(
            semantic_affinity
        )
        accepted_group_degree = torch.zeros(len(group_keys), dtype=torch.long)
        for candidate, _, _, _ in accepted:
            accepted_group_degree[candidate.left] += 1
            accepted_group_degree[candidate.right] += 1
        accepted_group_max_degree = (
            int(accepted_group_degree.max())
            if accepted_group_degree.numel()
            else 0
        )
        if accepted_group_max_degree > 1:
            raise RuntimeError(
                "Reciprocal-best grouping violated the matching invariant."
            )
        return PrototypeGroupingUpdate(
            group_ids=self.group_ids.clone(),
            group_count=group_count,
            changed=changed,
            frozen=bool(self.frozen),
            stable_epochs=int(self.stable_epochs),
            active_edges=len(proposed),
            max_affinity=assignment_max,
            mean_affinity=assignment_mean,
            assignment_overlap_max=overlap_max,
            assignment_overlap_mean=overlap_mean,
            assignment_jaccard_max=jaccard_max,
            assignment_jaccard_mean=jaccard_mean,
            assignment_candidate_edges=len(candidates),
            assignment_proposed_edges=len(proposed),
            assignment_accepted_edges=len(accepted),
            assignment_proposed_micro_pairs=proposed_micro_pairs,
            assignment_accepted_micro_pairs=tuple(accepted_micro_pairs),
            assignment_proposed_group_pairs=proposed_group_pairs,
            assignment_accepted_group_pairs=tuple(accepted_group_pairs),
            assignment_accepted_evidence=tuple(accepted_evidence),
            assignment_decisions=tuple(decisions),
            support=tuple(float(value) for value in assignment.support),
            semantic_refreshed=bool(semantic_enabled and semantic_refreshed),
            semantic_refresh_count=int(self.semantic_refresh_count),
            semantic_unique_pairs=int(semantic_unique_pairs),
            semantic_cross_micro_pairs=int(semantic_cross_pairs),
            semantic_candidate_edges=int(
                torch.triu(semantic_ready, diagonal=1).sum().item()
            ),
            semantic_proposed_edges=len(semantic_proposed_group_pairs),
            semantic_accepted_edges=len(semantic_accepted_group_pairs),
            semantic_proposed_micro_pairs=semantic_proposed_micro_pairs,
            semantic_accepted_micro_pairs=tuple(
                semantic_accepted_micro_pairs
            ),
            semantic_proposed_group_pairs=semantic_proposed_group_pairs,
            semantic_accepted_group_pairs=tuple(
                semantic_accepted_group_pairs
            ),
            semantic_max_affinity=semantic_max,
            semantic_mean_affinity=semantic_mean,
            semantic_support=tuple(float(value) for value in semantic_support),
            merge_provenance=tuple(merge_provenance),
            accepted_group_max_degree=accepted_group_max_degree,
        )
