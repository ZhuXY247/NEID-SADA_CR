"""Compact representation-space diagnostics shared by warm-up and Stage 3."""

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits

from utils.tools import clustering_score


def build_true_labels_and_groups(data):
    """Return full labels and known/unknown groups in semi-dataset order."""
    label2id = {
        str(label).lower().strip(): index
        for index, label in enumerate(data.all_label_list)
    }
    known = {str(label).lower().strip() for label in data.known_label_list}
    examples = list(data.train_labeled_examples) + list(data.train_unlabeled_examples)
    labels = []
    groups = []
    for example in examples:
        label = str(getattr(example, "label", "")).lower().strip()
        labels.append(label2id.get(label, -1))
        groups.append(0 if label in known else 1)
    return torch.tensor(labels, dtype=torch.long), torch.tensor(groups, dtype=torch.long)


def _stratified_indices(labels, max_samples, seed):
    labels = labels.cpu().numpy()
    if max_samples <= 0 or len(labels) <= max_samples:
        return np.arange(len(labels), dtype=np.int64)

    rng = np.random.default_rng(int(seed))
    classes = [label for label in np.unique(labels) if label >= 0]
    per_class = max(1, max_samples // max(len(classes), 1))
    selected = []
    remaining = []
    for label in classes:
        indices = np.flatnonzero(labels == label)
        rng.shuffle(indices)
        selected.extend(indices[:per_class].tolist())
        remaining.extend(indices[per_class:].tolist())
    missing = max_samples - len(selected)
    if missing > 0 and remaining:
        selected.extend(
            rng.choice(remaining, size=min(missing, len(remaining)), replace=False).tolist()
        )
    selected = np.asarray(selected[:max_samples], dtype=np.int64)
    rng.shuffle(selected)
    return selected


def log_geometry_summary(args, features, labels, groups, num_labels, tag):
    """Log representation geometry without using it as a training label."""
    sample_indices = _stratified_indices(
        labels,
        int(getattr(args, "feature_diag_max_samples", 8000)),
        args.seed,
    )
    sample_indices = torch.as_tensor(sample_indices, dtype=torch.long)
    features = F.normalize(features[sample_indices].float(), dim=1).cpu().numpy()
    labels = labels[sample_indices].cpu().numpy()
    groups = groups[sample_indices].cpu().numpy()
    valid = labels >= 0
    features, labels, groups = features[valid], labels[valid], groups[valid]
    sample_count = len(labels)
    if sample_count <= 1:
        print(f"[geometry:{tag}] skipped valid_samples={sample_count}")
        return

    neighbor_count = min(
        max(1, int(getattr(args, "feature_diag_knn_k", 10))) + 1,
        sample_count,
    )
    nearest = NearestNeighbors(
        n_neighbors=neighbor_count, metric="cosine", algorithm="brute"
    ).fit(features)
    neighbor_indices = nearest.kneighbors(features, return_distance=False)
    neighbor_indices = neighbor_indices[:, 1:]
    same_label = labels[neighbor_indices] == labels[:, None]
    same_group = groups[neighbor_indices] == groups[:, None]
    known_mask = groups == 0
    unknown_mask = groups == 1
    class_knn = {
        int(label): float(same_label[labels == label].mean())
        for label in np.unique(labels)
    }
    known_class_knn = [
        class_knn[int(label)] for label in np.unique(labels[known_mask])
    ]
    unknown_class_knn = [
        class_knn[int(label)] for label in np.unique(labels[unknown_mask])
    ]

    class_ids = sorted(np.unique(labels).tolist())
    centers = np.stack(
        [F.normalize(torch.from_numpy(features[labels == label].mean(axis=0)), dim=0).numpy()
         for label in class_ids]
    )
    similarities = features @ centers.T
    class_to_column = {label: column for column, label in enumerate(class_ids)}
    own_similarity = np.asarray(
        [similarities[row, class_to_column[label]] for row, label in enumerate(labels)]
    )
    for row, label in enumerate(labels):
        similarities[row, class_to_column[label]] = -np.inf
    margin = own_similarity - similarities.max(axis=1)

    cluster_count = min(int(num_labels), sample_count)
    with threadpool_limits(limits=1):
        predictions = KMeans(
            n_clusters=cluster_count,
            n_init=max(1, int(getattr(args, "feature_diag_kmeans_n_init", 10))),
            random_state=args.seed,
            algorithm="lloyd",
        ).fit_predict(features)
    scores = clustering_score(labels, predictions)
    print(
        f"[geometry:{tag}] n={sample_count} "
        f"knn={same_label.mean():.4f} "
        f"known_knn={same_label[known_mask].mean() if known_mask.any() else 0.0:.4f} "
        f"unknown_knn={same_label[unknown_mask].mean() if unknown_mask.any() else 0.0:.4f} "
        f"known_knn_macro={np.mean(known_class_knn) if known_class_knn else 0.0:.4f} "
        f"unknown_knn_macro={np.mean(unknown_class_knn) if unknown_class_knn else 0.0:.4f} "
        f"unknown_knn_min={min(unknown_class_knn) if unknown_class_knn else 0.0:.4f} "
        f"group_purity={same_group.mean():.4f} "
        f"known_margin={margin[known_mask].mean() if known_mask.any() else 0.0:.4f} "
        f"unknown_margin={margin[unknown_mask].mean() if unknown_mask.any() else 0.0:.4f} "
        f"oracle_ACC={scores['ACC']:.2f} oracle_ARI={scores['ARI']:.2f} "
        f"oracle_NMI={scores['NMI']:.2f}"
    )
    print(
        f"[geometry_classes:{tag}] "
        f"class_knn={{{', '.join(f'{label}: {value:.4f}' for label, value in sorted(class_knn.items()))}}}"
    )
