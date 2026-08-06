"""Single source of truth for Stage-3 augmentation strengths."""

DEFAULT_RANDOM_MASK_RATIO = 0.25
DEFAULT_RANDOM_REPLACE_RATIO = 0.25
DEFAULT_RANDOM_SWAP_RATIO = 0.25

TOKEN_AUGMENTATIONS = frozenset(
    {"SADA", "random_mask", "random_replace", "random_swap"}
)


def effective_augmentation_ratio(args):
    """Return the active strategy's actual configured token-change ratio."""
    strategy = str(args.view_strategy)
    if strategy == "SADA":
        return float(args.noise_ratio)
    if strategy == "random_mask":
        return float(args.random_mask_ratio)
    if strategy == "random_replace":
        return float(args.random_replace_ratio)
    if strategy == "random_swap":
        return float(args.random_swap_ratio)
    return 0.0
