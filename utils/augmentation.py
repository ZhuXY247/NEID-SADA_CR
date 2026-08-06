"""Stage-3 augmentation policies and random token operators.

SADA owns only its semantic-mask ratio sweep.  Random baselines use one
method-specific default each so that they remain fixed reference methods
rather than becoming additional hyper-parameter sweeps.
"""

import torch

from utils.tools import set_seed


def select_ranked_word_mask(
    scores,
    valid_mask,
    ratio,
    word_segment_ids=None,
):
    """Apply the single Stage-3 budget to a fixed word ranking.

    One lowest-noise word from the current utterance is always retained as a
    semantic anchor.  There are no per-segment quotas or secondary caps.
    Positive ratios select at least one word whenever another eligible word
    exists.  For fixed scores, increasing ratios therefore produces nested
    masks.
    """
    ratio = float(ratio)
    if not 0.0 <= ratio <= 1.0:
        raise ValueError("ratio must be in [0, 1].")
    if scores.shape != valid_mask.shape:
        raise ValueError("scores and valid_mask must have the same shape.")
    if word_segment_ids is not None and word_segment_ids.shape != scores.shape:
        raise ValueError("word_segment_ids must match the score table shape.")

    valid = valid_mask.to(dtype=torch.bool)
    requested_counts = torch.ceil(valid.sum(dim=1).float() * ratio).long()
    ranked_scores = scores.masked_fill(~valid, -float("inf"))
    selected = torch.zeros_like(scores)

    for batch_index, requested in enumerate(requested_counts.tolist()):
        valid_indices = torch.nonzero(
            valid[batch_index], as_tuple=False
        ).squeeze(1)
        if ratio <= 0.0 or valid_indices.numel() == 0:
            continue

        candidates = valid_indices
        if word_segment_ids is not None:
            segments = word_segment_ids[batch_index].to(scores.device)
            current = valid_indices[segments[valid_indices] == 1]
            if current.numel() > 0:
                protected = current[
                    torch.argsort(
                        ranked_scores[batch_index, current],
                        descending=False,
                        stable=True,
                    )[0]
                ]
                candidates = candidates[candidates != protected]

        if candidates.numel() == 0:
            continue
        count = min(max(1, int(requested)), int(candidates.numel()))
        order = torch.argsort(
            ranked_scores[batch_index, candidates],
            descending=True,
            stable=True,
        )
        selected[batch_index, candidates[order[:count]]] = 1.0

    return selected * valid.to(dtype=scores.dtype)


class AugmentationViewGenerator:
    """Generate random token baselines without touching special tokens."""

    def __init__(self, tokenizer, seed):
        set_seed(seed)
        self.tokenizer = tokenizer
        special_ids = set(int(value) for value in tokenizer.all_special_ids)
        self.random_token_candidates = torch.tensor(
            [index for index in range(len(tokenizer)) if index not in special_ids],
            dtype=torch.long,
        )

    def _eligible_token_mask(self, ids):
        special = torch.tensor(
            [
                self.tokenizer.get_special_tokens_mask(
                    row.tolist(), already_has_special_tokens=True
                )
                for row in ids
            ],
            dtype=torch.bool,
            device=ids.device,
        )
        pad_token_id = self.tokenizer.pad_token_id
        if pad_token_id is not None:
            special = special | ids.eq(int(pad_token_id))
        return ~special

    def random_token_replace(self, ids, replace_probability):
        """Replace a fixed fraction of ordinary tokens with random token IDs."""
        probability = float(replace_probability)
        if not 0.0 <= probability <= 1.0:
            raise ValueError("replace_probability must be in [0, 1].")
        ids = ids.clone()
        eligible = self._eligible_token_mask(ids)
        selected = torch.zeros_like(eligible)
        for row_index, row_eligible in enumerate(eligible):
            positions = torch.nonzero(row_eligible, as_tuple=False).squeeze(1)
            selected_count = min(
                int(positions.numel()),
                int(round(float(positions.numel()) * probability)),
            )
            if selected_count > 0:
                chosen = positions[
                    torch.randperm(positions.numel(), device=positions.device)[
                        :selected_count
                    ]
                ]
                selected[row_index, chosen] = True
        candidate_indices = torch.randint(
            self.random_token_candidates.numel(),
            ids.shape,
            device=ids.device,
        )
        candidates = self.random_token_candidates.to(ids.device)[candidate_indices]
        collisions = selected & candidates.eq(ids)
        if collisions.any():
            candidate_indices = (
                candidate_indices + collisions.long()
            ) % self.random_token_candidates.numel()
            candidates = self.random_token_candidates.to(ids.device)[candidate_indices]
        ids[selected] = candidates[selected]
        return ids

    def random_token_swap(self, ids, swap_probability):
        """Cyclically permute a fixed fraction of ordinary token positions."""
        probability = float(swap_probability)
        if not 0.0 <= probability <= 1.0:
            raise ValueError("swap_probability must be in [0, 1].")
        ids = ids.clone()
        eligible = self._eligible_token_mask(ids)
        outputs = []
        for row, row_eligible in zip(ids, eligible):
            output = row.clone()
            positions = torch.nonzero(row_eligible, as_tuple=False).squeeze(1)
            selected_count = min(
                int(positions.numel()),
                int(round(float(positions.numel()) * probability)),
            )
            if selected_count >= 2:
                selected = positions[
                    torch.randperm(positions.numel(), device=positions.device)[
                        :selected_count
                    ]
                ]
                shift = int(
                    torch.randint(
                        1, selected_count, (1,), device=positions.device
                    ).item()
                )
                output[selected] = row[selected.roll(shift)]
            outputs.append(output)
        return torch.stack(outputs, dim=0)
