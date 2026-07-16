"""Stage 1.5 representation warm-up manager."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from tqdm import tqdm, trange
from transformers import get_linear_schedule_with_warmup

from models import CLBert
from utils.geometry_diagnostics import build_true_labels_and_groups, log_geometry_summary
from utils.parallel import (
    barrier,
    get_model_backbone,
    get_wrapped_state_dict,
    is_main_process,
    tqdm_kwargs,
    unwrap_parallel_model,
    wrap_model,
)
from utils.tools import set_seed


class RepresentationWarmupManager:
    """Build a discovery-friendly embedding space before prototype training."""

    def __init__(self, args, data):
        set_seed(args.seed)
        self.device = args.device if getattr(args, "distributed", False) else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.n_known = int(data.n_known_cls)
        self.model = CLBert(
            args.bert_model,
            device=self.device,
            feat_dim=args.feat_dim,
            num_labels=max(self.n_known, 1),
        )
        self.model = self.model.to(self.device)
        self.model = wrap_model(
            self.model, self.device, distributed=getattr(args, "distributed", False)
        )

        epochs = max(1, int(getattr(args, "repr_warmup_epochs", 1)))
        self.num_train_optimization_steps = len(data.train_semi_train_dataloader) * epochs
        self.optimizer, self.scheduler = self.get_optimizer(args)

    def load_pretrained_model(self, pretrained_model):
        """Initialize from Step1 backbone and known classifier when available."""
        if pretrained_model is None:
            return

        raw = unwrap_parallel_model(self.model)
        pretrained_backbone = get_model_backbone(pretrained_model).state_dict()
        get_model_backbone(self.model).load_state_dict(pretrained_backbone, strict=False)

        state_dict = get_wrapped_state_dict(pretrained_model)
        if "classifier.weight" not in state_dict:
            return

        src_weight = state_dict["classifier.weight"]
        src_bias = state_dict.get("classifier.bias")
        if raw.classifier.weight.shape != src_weight.shape:
            return

        with torch.no_grad():
            raw.classifier.weight.copy_(src_weight.to(raw.classifier.weight.device))
            if src_bias is not None and raw.classifier.bias is not None:
                raw.classifier.bias.copy_(src_bias.to(raw.classifier.bias.device))

    @torch.no_grad()
    def _build_feature_bank(self, data, args):
        """Extract normalized semi-train features in dataset-index order."""
        model = self.model
        model.eval()
        total = len(data.train_semi_dataset)
        feature_bank = torch.empty(total, args.feat_dim, device=self.device)
        for batch in tqdm(
            data.train_semi_dataloader,
            **tqdm_kwargs(desc="Warmup Feature Bank"),
        ):
            batch = tuple(t.to(self.device) for t in batch)
            input_ids, input_mask, segment_ids, indices = batch[0], batch[1], batch[2], batch[5]
            view = {
                "input_ids": input_ids,
                "attention_mask": input_mask,
                "token_type_ids": segment_ids,
            }
            features = model(view)["features"].detach()
            feature_bank[indices.long()] = features
        return F.normalize(feature_bank, dim=1)

    @torch.no_grad()
    def _build_mutual_positive_indices(self, feature_bank, args):
        """Build mutual-kNN positives; fall back to self when no mutual neighbor exists."""
        k = max(1, int(getattr(args, "repr_warmup_neighbor_k", 10)))
        chunk_size = max(64, int(getattr(args, "repr_warmup_neighbor_chunk_size", 512)))
        total = int(feature_bank.size(0))
        k = min(k, max(total - 1, 1))
        knn = torch.empty(total, k, dtype=torch.long, device="cpu")

        for start in range(0, total, chunk_size):
            end = min(start + chunk_size, total)
            sims = torch.matmul(feature_bank[start:end].float(), feature_bank.T.float())
            row = torch.arange(end - start, device=self.device)
            col = torch.arange(start, end, device=self.device)
            sims[row, col] = -float("inf")
            knn[start:end] = sims.topk(k=k, dim=1).indices.cpu()

        rows = knn.numpy()
        neighbor_sets = [set(row.tolist()) for row in rows]
        positives = torch.full((total, k), -1, dtype=torch.long)
        mutual_counts = []
        fallback_count = 0
        for idx in range(total):
            mutual = [nbr for nbr in rows[idx].tolist() if idx in neighbor_sets[nbr]]
            if mutual:
                positives[idx, :len(mutual)] = torch.tensor(mutual, dtype=torch.long)
                mutual_counts.append(len(mutual))
            else:
                positives[idx, 0] = idx
                mutual_counts.append(0)
                fallback_count += 1

        if is_main_process():
            avg_mutual = sum(mutual_counts) / max(len(mutual_counts), 1)
            print(
                "[repr_warmup_nn] "
                f"k={k} avg_mutual={avg_mutual:.2f} "
                f"self_fallback={fallback_count}/{total}"
            )
        return positives.to(self.device)

    def _neighbor_contrastive_loss(self, anchors, anchor_indices, feature_bank,
                                   positive_indices, temperature):
        """Contrast anchors against a frozen feature bank using mutual-neighbor positives."""
        logits = torch.matmul(anchors.float(), feature_bank.T.float()) / temperature
        logits = logits - logits.max(dim=1, keepdim=True).values.detach()
        pos_idx = positive_indices[anchor_indices.long()]
        pos_valid = pos_idx >= 0
        pos_logits = logits.gather(1, pos_idx.clamp_min(0))
        pos_logits = pos_logits.masked_fill(~pos_valid, -float("inf"))
        log_pos = torch.logsumexp(pos_logits, dim=1)
        log_den = torch.logsumexp(logits, dim=1)
        valid_anchor = pos_valid.any(dim=1)
        if not valid_anchor.any():
            return anchors.sum() * 0.0
        return -(log_pos[valid_anchor] - log_den[valid_anchor]).mean()

    def train(self, args, data):
        """Warm up embeddings before enabling mutual-neighbor pseudo positives."""
        model = self.model
        raw = unwrap_parallel_model(model)
        discovery_weight = float(getattr(args, "repr_warmup_discovery_weight", 1.0))
        repr_supervised_weight = float(getattr(args, "repr_warmup_sup_weight", 0.35))
        ce_weight = float(getattr(args, "repr_warmup_ce_weight", 0.1))
        temperature = float(args.repr_warmup_temp)
        grad_clip = float(getattr(args, "grad_clip", 1.0))
        instance_epochs = max(0, int(getattr(args, "repr_warmup_instance_epochs", 2)))
        true_labels, groups = build_true_labels_and_groups(data)
        feature_bank = None

        for epoch in trange(int(args.repr_warmup_epochs), **tqdm_kwargs(desc="Stage 1.5 Warmup")):
            data.set_epoch(epoch)
            use_neighbors = epoch >= instance_epochs
            positive_indices = None
            if use_neighbors:
                if feature_bank is None:
                    feature_bank = self._build_feature_bank(data, args)
                positive_indices = self._build_mutual_positive_indices(feature_bank, args)
            model.train()
            totals = {"loss": 0.0, "discovery": 0.0, "sup": 0.0, "ce": 0.0}
            steps = 0
            labeled_seen = 0
            total_seen = 0

            for batch in tqdm(
                data.train_semi_train_dataloader,
                **tqdm_kwargs(desc="Warmup Iteration"),
            ):
                batch = tuple(t.to(self.device) for t in batch)
                input_ids, input_mask, segment_ids, label_ids, indices = (
                    batch[0], batch[1], batch[2], batch[3], batch[5]
                )
                view = {
                    "input_ids": input_ids,
                    "attention_mask": input_mask,
                    "token_type_ids": segment_ids,
                }
                labeled_mask = label_ids >= 0

                # 一次 DDP forward 生成两份独立 dropout 视图，随后按 batch 拆分。
                paired_view = {
                    key: torch.cat([value, value], dim=0)
                    for key, value in view.items()
                }
                paired_output = model(paired_view)
                features_one, features_two = paired_output["features"].split(input_ids.size(0))
                logits_one, logits_two = paired_output["logits"].split(input_ids.size(0))
                features = torch.stack([features_one, features_two], dim=1)

                if use_neighbors:
                    anchors = torch.cat([features_one, features_two], dim=0)
                    anchor_indices = torch.cat([indices, indices], dim=0)
                    loss_discovery = self._neighbor_contrastive_loss(
                        anchors,
                        anchor_indices,
                        feature_bank,
                        positive_indices,
                        temperature,
                    )
                else:
                    instance_targets = torch.arange(input_ids.size(0), device=self.device)
                    loss_discovery = raw.loss_cl(
                        features,
                        label=instance_targets,
                        temperature=temperature,
                        base_temperature=temperature,
                    )
                if labeled_mask.any():
                    labeled_features = features[labeled_mask]
                    labeled_targets = label_ids[labeled_mask]
                    loss_sup = raw.loss_cl(
                        labeled_features,
                        label=labeled_targets,
                        temperature=temperature,
                        base_temperature=temperature,
                    )
                    ce_logits = torch.cat(
                        [logits_one[labeled_mask], logits_two[labeled_mask]],
                        dim=0,
                    )
                    ce_targets = torch.cat([labeled_targets, labeled_targets], dim=0)
                    loss_ce = F.cross_entropy(ce_logits, ce_targets)
                else:
                    loss_sup = features.sum() * 0.0
                    loss_ce = features.sum() * 0.0

                loss = (
                    discovery_weight * loss_discovery
                    + repr_supervised_weight * loss_sup
                    + ce_weight * loss_ce
                )
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                self.optimizer.step()
                self.scheduler.step()

                batch_size = int(input_ids.size(0))
                totals["loss"] += float(loss.detach().item())
                totals["discovery"] += float(loss_discovery.detach().item())
                totals["sup"] += float(loss_sup.detach().item())
                totals["ce"] += float(loss_ce.detach().item())
                labeled_seen += int(labeled_mask.sum().item())
                total_seen += batch_size
                steps += 1

            feature_bank = self._build_feature_bank(data, args)
            if is_main_process():
                log_geometry_summary(
                    args,
                    feature_bank.detach().cpu(),
                    true_labels,
                    groups,
                    len(data.all_label_list),
                    tag=f"repr_warmup_epoch{epoch + 1}",
                )
            barrier()
            if is_main_process() and steps > 0:
                print(
                    "[repr_warmup] "
                    f"epoch={epoch + 1} "
                    f"mode={'mutual_knn' if use_neighbors else 'instance'} "
                    f"loss={totals['loss'] / steps:.4f} "
                    f"discovery={totals['discovery'] / steps:.4f} "
                    f"sup={totals['sup'] / steps:.4f} "
                    f"ce={totals['ce'] / steps:.4f} "
                    f"labeled_frac={labeled_seen / max(total_seen, 1):.4f}"
                )

    def get_optimizer(self, args):
        lr = float(getattr(args, "lr_repr_warmup", 1e-5))
        no_decay = ["bias", "LayerNorm.bias", "LayerNorm.weight"]
        param_optimizer = [
            (name, parameter)
            for name, parameter in self.model.named_parameters()
            if parameter.requires_grad
        ]
        grouped = [
            {
                "params": [
                    p for n, p in param_optimizer if not any(nd in n for nd in no_decay)
                ],
                "weight_decay": 0.01,
            },
            {
                "params": [
                    p for n, p in param_optimizer if any(nd in n for nd in no_decay)
                ],
                "weight_decay": 0.0,
            },
        ]
        optimizer = AdamW(grouped, lr=lr)
        warmup_steps = int(float(args.warmup_proportion) * self.num_train_optimization_steps)
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=self.num_train_optimization_steps,
        )
        return optimizer, scheduler
