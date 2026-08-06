"""Step 1.5: evidence-backed shared representation calibration."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm, trange
from transformers import get_linear_schedule_with_warmup

from models import CLBert
from utils.geometry_diagnostics import (
    build_true_labels_and_groups,
    log_geometry_summary,
)
from utils.parallel import (
    barrier,
    get_model_backbone,
    get_rank,
    get_world_size,
    get_wrapped_state_dict,
    is_main_process,
    tqdm_kwargs,
    unwrap_parallel_model,
    wrap_model,
)
from utils.samplers import TwoStreamBatchSampler
from utils.tools import set_seed


class RepresentationWarmupManager:
    """Calibrate one shared projection for Steps 2 and 3.

    This preserves the objective used by the three empirically successful
    warm-up epochs: every example uses same-instance dropout contrast, while
    labeled examples additionally use supervised contrast and known-class CE.
    There is no later objective switch. The Step-1 BERT encoder stays frozen
    because the observed gains came from calibrating the context/projection
    heads.
    """

    def __init__(self, args, data):
        set_seed(args.seed)
        self.device = (
            args.device
            if getattr(args, "distributed", False)
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.n_known = int(data.n_known_cls)
        self.with_speaker = bool(int(getattr(args, "with_speaker", 0)))
        if self.n_known <= 0:
            raise ValueError("Step 1.5 requires at least one known class.")
        self.model = CLBert(
            args.bert_model,
            device=self.device,
            feat_dim=args.feat_dim,
            num_labels=self.n_known,
            classifier_num_labels=self.n_known,
            context_fusion_enabled=bool(
                int(getattr(args, "context_fusion_enabled", 1))
            ),
            with_speaker=self.with_speaker,
            cluster_feature_mode="projection",
            enable_centroids=False,
        ).to(self.device)
        # The three improving epochs in both runs had a frozen BERT encoder.
        # Excluding it from autograd and the optimizer makes that contract real
        # instead of retaining an inactive learning-rate group.
        get_model_backbone(self.model).base_model.requires_grad_(False)
        self.model = wrap_model(
            self.model,
            self.device,
            distributed=getattr(args, "distributed", False),
        )
        self.train_dataloader = self._build_train_dataloader(args, data)
        self.num_train_optimization_steps = (
            len(self.train_dataloader)
            * int(args.repr_warmup_schedule_epochs)
        )
        self.optimizer, self.scheduler = self.get_optimizer(args)

    @staticmethod
    def _build_train_dataloader(args, data):
        """Cover every unlabeled sample once while cycling labeled anchors."""
        batch_size = int(args.train_batch_size)
        labels = data.semi_label_ids.detach().cpu()
        labeled_batch_size = 0
        if bool((labels >= 0).any()):
            labeled_batch_size = max(
                1,
                int(
                    round(
                        batch_size
                        * float(
                            getattr(args, "stage3_labeled_batch_ratio", 0.10)
                        )
                    )
                ),
            )
            labeled_batch_size = min(labeled_batch_size, batch_size - 1)
        sampler = TwoStreamBatchSampler(
            labels,
            batch_size=batch_size,
            labeled_batch_size=labeled_batch_size,
            seed=int(args.seed),
            rank=get_rank(),
            world_size=get_world_size(),
        )
        return DataLoader(data.train_semi_dataset, batch_sampler=sampler)

    def _view_from_batch(self, batch):
        view = {
            "input_ids": batch[0],
            "attention_mask": batch[1],
            "token_type_ids": batch[2],
            "special_tokens_mask": batch[4],
        }
        if self.with_speaker and len(batch) > 6:
            view["speaker_ids"] = batch[6]
        return view

    def load_pretrained_model(self, pretrained_model):
        """Initialize the shared representation from Step 1."""
        if pretrained_model is None:
            raise ValueError("Step 1.5 requires the Step-1 model.")

        raw = unwrap_parallel_model(self.model)
        pretrained_backbone = get_model_backbone(pretrained_model).state_dict()
        get_model_backbone(self.model).load_state_dict(
            pretrained_backbone, strict=False
        )
        state_dict = get_wrapped_state_dict(pretrained_model)
        if "classifier.weight" not in state_dict:
            raise KeyError("Step-1 checkpoint has no known-class classifier.")
        src_weight = state_dict["classifier.weight"]
        src_bias = state_dict.get("classifier.bias")
        if raw.classifier.weight.shape != src_weight.shape:
            raise ValueError(
                "Step-1/Step-1.5 classifier shape mismatch: "
                f"source={tuple(src_weight.shape)} "
                f"target={tuple(raw.classifier.weight.shape)}"
            )
        with torch.no_grad():
            raw.classifier.weight.copy_(
                src_weight.to(raw.classifier.weight.device)
            )
            if src_bias is not None and raw.classifier.bias is not None:
                raw.classifier.bias.copy_(
                    src_bias.to(raw.classifier.bias.device)
                )

    @torch.no_grad()
    def _build_feature_bank(self, data, args):
        """Extract normalized semi-train features in dataset-index order."""
        was_training = self.model.training
        self.model.eval()
        total = len(data.train_semi_dataset)
        feature_bank = torch.empty(total, args.feat_dim, device=self.device)
        for batch in tqdm(
            data.train_semi_dataloader,
            **tqdm_kwargs(desc="Warmup Feature Bank"),
        ):
            batch = tuple(t.to(self.device) for t in batch)
            features = self.model(
                self._view_from_batch(batch), forward_mode="representation"
            )["features"].detach()
            feature_bank[batch[5].long()] = features
        self.model.train(was_training)
        return F.normalize(feature_bank, dim=1)

    @torch.no_grad()
    def _extract_projection_features(self, dataloader):
        self.model.eval()
        features, labels = [], []
        for batch in dataloader:
            batch = tuple(t.to(self.device) for t in batch)
            features.append(
                self.model(
                    self._view_from_batch(batch),
                    forward_mode="representation",
                )["features"].detach()
            )
            labels.append(batch[3].detach())
        if not features:
            return None, None
        return torch.cat(features, dim=0), torch.cat(labels, dim=0)

    @torch.no_grad()
    def _known_dev_projection_score(self, data):
        """Select Step-1.5 state using only labeled-known train/dev data."""
        if (
            self.n_known <= 0
            or data.train_labeled_full_dataloader is None
            or data.eval_dataloader is None
        ):
            return None
        train_features, train_labels = self._extract_projection_features(
            data.train_labeled_full_dataloader
        )
        dev_features, dev_labels = self._extract_projection_features(
            data.eval_dataloader
        )
        if train_features is None or dev_features is None:
            return None

        centers, valid_classes = [], []
        for label in range(self.n_known):
            class_mask = train_labels == label
            if class_mask.any():
                centers.append(
                    F.normalize(train_features[class_mask].mean(dim=0), dim=0)
                )
                valid_classes.append(label)
        if not centers:
            return None
        centers = torch.stack(centers)
        predictions = torch.as_tensor(valid_classes, device=self.device)[
            torch.matmul(
                F.normalize(dev_features, dim=1), centers.T
            ).argmax(dim=1)
        ]
        recalls = []
        for label in valid_classes:
            class_mask = dev_labels == label
            if class_mask.any():
                recalls.append(
                    (predictions[class_mask] == label).float().mean()
                )
        if not recalls:
            return None
        return float(torch.stack(recalls).mean().item())

    def train(self, args, data):
        """Calibrate the shared projection with one consistent objective."""
        raw = unwrap_parallel_model(self.model)
        discovery_weight = float(args.repr_warmup_discovery_weight)
        supervised_weight = float(args.repr_warmup_sup_weight)
        ce_weight = float(args.repr_warmup_ce_weight)
        temperature = float(args.repr_warmup_temp)
        total_epochs = int(args.repr_warmup_epochs)
        if min(
            discovery_weight,
            supervised_weight,
            ce_weight,
        ) < 0.0:
            raise ValueError("Step-1.5 weights must be non-negative.")

        true_labels, groups = build_true_labels_and_groups(data)
        best_observed_score = float("-inf")
        selected_score = None
        selected_epoch = None
        selected_state = None

        for epoch in trange(
            total_epochs,
            **tqdm_kwargs(desc="Stage 1.5 Warmup"),
        ):
            data.set_epoch(epoch)
            sampler = getattr(self.train_dataloader, "batch_sampler", None)
            if sampler is not None and hasattr(sampler, "set_epoch"):
                sampler.set_epoch(epoch)

            self.model.train()
            totals = {
                "loss": 0.0,
                "instance": 0.0,
                "sup": 0.0,
                "ce": 0.0,
            }
            steps = 0
            labeled_seen = 0
            total_seen = 0
            for batch in tqdm(
                self.train_dataloader,
                **tqdm_kwargs(desc="Warmup Iteration"),
            ):
                batch = tuple(t.to(self.device) for t in batch)
                labels = batch[3]
                labeled_mask = labels >= 0
                view = self._view_from_batch(batch)
                paired_view = {
                    key: torch.cat([value, value], dim=0)
                    for key, value in view.items()
                }
                output = self.model(paired_view, forward_mode="known")
                features_one, features_two = output["features"].split(
                    batch[0].size(0)
                )
                logits_one, logits_two = output["logits"].split(
                    batch[0].size(0)
                )
                features = torch.stack([features_one, features_two], dim=1)

                # Preserve the successful epoch-1..3 geometry objective:
                # labeled and unlabeled samples both receive a noise-free
                # same-instance positive; labels only add the two losses below.
                loss_instance = raw.loss_cl(
                    features,
                    label=torch.arange(
                        features.size(0), device=features.device
                    ),
                    temperature=temperature,
                    base_temperature=temperature,
                )

                if labeled_mask.any():
                    known_features = features[labeled_mask]
                    known_targets = labels[labeled_mask].long()
                    loss_supervised = raw.loss_cl(
                        known_features,
                        label=known_targets,
                        temperature=temperature,
                        base_temperature=temperature,
                    )
                    ce_logits = torch.cat(
                        [logits_one[labeled_mask], logits_two[labeled_mask]],
                        dim=0,
                    )
                    ce_targets = torch.cat(
                        [known_targets, known_targets], dim=0
                    )
                    loss_ce = F.cross_entropy(ce_logits, ce_targets)
                else:
                    loss_supervised = features.sum() * 0.0
                    loss_ce = features.sum() * 0.0

                loss = (
                    discovery_weight * loss_instance
                    + supervised_weight * loss_supervised
                    + ce_weight * loss_ce
                )
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), args.grad_clip)
                self.optimizer.step()
                self.scheduler.step()

                totals["loss"] += float(loss.detach().item())
                totals["instance"] += float(loss_instance.detach().item())
                totals["sup"] += float(loss_supervised.detach().item())
                totals["ce"] += float(loss_ce.detach().item())
                labeled_seen += int(labeled_mask.sum().item())
                total_seen += int(batch[0].size(0))
                steps += 1

            current_feature_bank = self._build_feature_bank(data, args)
            selection_score = self._known_dev_projection_score(data)
            if selection_score is not None:
                best_observed_score = max(best_observed_score, selection_score)
                if (
                    selected_score is None
                    or selection_score > selected_score
                ):
                    selected_score = selection_score
                    selected_epoch = epoch + 1
                    if is_main_process():
                        selected_state = {
                            key: value.detach().cpu().clone()
                            for key, value in raw.state_dict().items()
                        }
            if is_main_process():
                log_geometry_summary(
                    args,
                    current_feature_bank.detach().cpu(),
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
                    "mode=instance_calibration backbone=frozen "
                    f"loss={totals['loss'] / steps:.4f} "
                    f"instance={totals['instance'] / steps:.4f} "
                    f"sup={totals['sup'] / steps:.4f} "
                    f"ce={totals['ce'] / steps:.4f} "
                    f"labeled_frac={labeled_seen / max(total_seen, 1):.4f} "
                    "known_dev_center_macro_recall="
                    f"{selection_score if selection_score is not None else float('nan'):.4f}"
                )

        if selected_epoch is None:
            raise RuntimeError(
                "Step 1.5 could not select a checkpoint from labeled-known dev data."
            )
        if is_main_process():
            if selected_state is None:
                raise RuntimeError("Rank 0 has no selected Step-1.5 state.")
            raw.load_state_dict(selected_state, strict=True)
            print(
                "[repr_warmup_selection] "
                f"restored_epoch={selected_epoch} "
                f"known_dev_center_macro_recall={selected_score:.4f} "
                f"best_observed={best_observed_score:.4f}"
            )
        barrier()

    def get_optimizer(self, args):
        """Optimize only the context/projection/classifier calibration heads."""
        head_lr = float(args.lr_repr_warmup)
        if head_lr <= 0:
            raise ValueError("Step-1.5 learning rate must be positive.")
        no_decay = ["bias", "LayerNorm.bias", "LayerNorm.weight"]
        raw = unwrap_parallel_model(self.model)
        head_parameters = []
        for module_name in ("context_pooler", "head", "classifier"):
            module = getattr(raw, module_name)
            head_parameters.extend(
                (f"{module_name}.{name}", parameter)
                for name, parameter in module.named_parameters()
                if parameter.requires_grad
            )
        if not head_parameters:
            raise RuntimeError("Step-1.5 has no trainable calibration parameters.")

        grouped = []
        for use_decay in (True, False):
            parameters = [
                parameter
                for name, parameter in head_parameters
                if (not any(item in name for item in no_decay)) == use_decay
            ]
            if parameters:
                grouped.append(
                    {
                        "params": parameters,
                        "lr": head_lr,
                        "weight_decay": 0.01 if use_decay else 0.0,
                    }
                )
        optimizer = AdamW(grouped)
        warmup_steps = int(
            float(args.warmup_proportion) * self.num_train_optimization_steps
        )
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=self.num_train_optimization_steps,
        )
        if is_main_process():
            frozen_backbone_parameters = sum(
                parameter.numel()
                for parameter in raw.backbone.base_model.parameters()
            )
            print(
                "[repr_warmup_optimizer] "
                f"head_lr={head_lr:.2e} "
                f"frozen_backbone_params={frozen_backbone_parameters} "
                f"trainable_head_params={sum(p.numel() for _, p in head_parameters)} "
                "centroids_unused=True"
            )
        return optimizer, scheduler
