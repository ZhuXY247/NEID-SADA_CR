"""Stage-3 initialization capacity helpers with no tensor dependencies."""


def initial_micro_cluster_count(
    num_samples,
    reference_class_count,
    n_unknown_prototypes,
    overcluster_factor,
):
    """Resolve temporary KMeans size independently of formal prototype count.

    The pre-overcomplete class cardinality owns the over-clustering scale.  The
    formal unknown capacity is only a feasibility floor, so changing the latter
    from 5 to 23 does not turn TalkMoves' 60 temporary clusters into 168.
    """
    num_samples = int(num_samples)
    reference_class_count = int(reference_class_count)
    n_unknown_prototypes = int(n_unknown_prototypes)
    overcluster_factor = int(overcluster_factor)
    if num_samples <= 0:
        raise ValueError("Temporary over-clustering requires samples.")
    if reference_class_count <= 0 or n_unknown_prototypes <= 0:
        raise ValueError("Initialization cluster counts must be positive.")
    if overcluster_factor <= 0:
        raise ValueError("init_overcluster_factor must be positive.")
    requested = max(
        n_unknown_prototypes,
        reference_class_count * overcluster_factor,
    )
    return min(num_samples, requested)
