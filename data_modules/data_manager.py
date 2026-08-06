import copy
import csv
import json
import math
import os
import random
import types

import numpy as np
import torch
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler, TensorDataset
from transformers import AutoTokenizer

from torch.utils.data.distributed import DistributedSampler

from utils.parallel import is_distributed
from utils.tools import set_seed


def _sort_labels(labels):
    try:
        return sorted(labels, key=lambda x: float(x))
    except (ValueError, TypeError):
        return sorted(labels)


class Data:
    """负责数据读取、样本划分、特征转换与 DataLoader 构建。"""

    def __init__(self, args):
        """初始化数据集、标签划分与各类数据加载器。"""
        set_seed(args.seed)
        processor = DatasetProcessor()
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
        # max_seq_length 完全由 CLI 参数 --internal_max_seq_length 控制，不再硬编码。
        print(f"Using internal_max_seq_length={args.internal_max_seq_length} (from --internal_max_seq_length)")

        print(f"Loading INTERNAL dataset: {args.internal_dataset}")
        self.internal_data_dir = os.path.join(args.internal_data_dir, args.internal_dataset)
        self.all_label_list = processor.get_labels(self.internal_data_dir)
        self.n_known_cls = math.ceil(len(self.all_label_list) * args.known_cls_ratio)
        if self.n_known_cls > 0:
            self.known_label_list = list(
                np.random.choice(np.array(self.all_label_list), self.n_known_cls, replace=False))
        else:
            self.known_label_list = []

        self.num_labels = len(self.all_label_list)

        self.train_labeled_examples, self.train_unlabeled_examples = self.get_examples(processor, args, 'train')
        print('num_INTERNAL_labeled_samples', len(self.train_labeled_examples))
        print('num_INTERNAL_unlabeled_samples', len(self.train_unlabeled_examples))
        self.eval_examples = self.get_examples(processor, args, 'eval')
        self.test_examples = self.get_examples(processor, args, 'test')

        if str(args.input_strategy).upper() == "CONTEXT":
            train_dialogues = {
                example.dialogue_id
                for example in (
                    list(self.train_labeled_examples)
                    + list(self.train_unlabeled_examples)
                )
                if example.dialogue_id is not None
            }
            if (
                len(train_dialogues) <= 1
                and len(self.train_labeled_examples) + len(self.train_unlabeled_examples) > 100
            ):
                message = (
                    "CONTEXT input has no recoverable dialogue boundaries. "
                    "Add dialogue_id/conversation_id to the TSV or blank transcript separators."
                )
                if str(getattr(args, "context_boundary_policy", "strict")) == "strict":
                    raise ValueError(message)
                print(f"[Warning] {message} Proceeding because allow_flat was requested.")

        if self.n_known_cls > 0:
            label_map = {label: i for i, label in enumerate(self.known_label_list)}
            counts = np.zeros(self.n_known_cls)
            for example in self.train_labeled_examples:
                if example.label in label_map:
                    counts[label_map[example.label]] += 1
            if (counts == 0).any():
                missing = [
                    self.known_label_list[idx]
                    for idx in np.flatnonzero(counts == 0).tolist()
                ]
                raise ValueError(f"Known classes without labeled training samples: {missing}")
            epsilon = 1e-5
            weights = 1.0 / (counts + epsilon)
            weights = weights / np.mean(weights)
            self.class_weights = torch.FloatTensor(weights).to(args.device)
            print(f"Class weights: {self.class_weights}")
            self.train_labeled_dataloader = self.get_loader(
                self.train_labeled_examples, args, 'train',
                max_seq_length=args.internal_max_seq_length,
                label_list=self.known_label_list,
                batch_size=args.pretrain_batch_size,
                tokenizer=tokenizer
            )
            self.train_labeled_full_dataloader = self.get_loader(
                self.train_labeled_examples, args, 'full',
                max_seq_length=args.internal_max_seq_length,
                label_list=self.known_label_list,
                batch_size=args.pretrain_batch_size,
                tokenizer=tokenizer
            )

            self.train_distillation_dataloader = self.get_loader(
                self.train_labeled_examples, args, 'train',
                max_seq_length=args.internal_max_seq_length,
                label_list=self.known_label_list,
                batch_size=args.distillation_batch_size,
                tokenizer=tokenizer
            )
            self.train_distillation_full_dataloader = self.get_loader(
                self.train_labeled_examples, args, 'full',
                max_seq_length=args.internal_max_seq_length,
                label_list=self.known_label_list,
                batch_size=args.distillation_batch_size,
                tokenizer=tokenizer
            )
        else:
            self.train_labeled_dataloader = None
            self.train_labeled_full_dataloader = None
            self.train_distillation_dataloader = None
            self.train_distillation_full_dataloader = None
            self.class_weights = None

        (
            self.semi_input_ids,
            self.semi_input_mask,
            self.semi_segment_ids,
            self.semi_label_ids,
            self.semi_special_mask,
            self.semi_speaker_ids,
        ) = self.get_semi(
            self.train_labeled_examples, self.train_unlabeled_examples, args, tokenizer)
        self.train_semi_dataset, self.train_semi_dataloader = self.get_semi_loader(
            self.semi_input_ids, self.semi_input_mask, self.semi_segment_ids, self.semi_label_ids, self.semi_special_mask, self.semi_speaker_ids, args)
        self.train_semi_pretrain_dataloader = self.get_semi_train_loader(
            self.semi_input_ids, self.semi_input_mask, self.semi_segment_ids, self.semi_label_ids, self.semi_special_mask, self.semi_speaker_ids,
            args, batch_size=args.pretrain_batch_size
        )
        self.train_semi_train_dataloader = self.get_semi_train_loader(
            self.semi_input_ids, self.semi_input_mask, self.semi_segment_ids, self.semi_label_ids, self.semi_special_mask, self.semi_speaker_ids, args
        )

        self.eval_dataloader = self.get_loader(
            self.eval_examples, args, 'eval',
            max_seq_length=args.internal_max_seq_length,
            label_list=self.known_label_list,
            batch_size=args.eval_batch_size,
            tokenizer=tokenizer
        )
        self.test_dataloader = self.get_loader(
            self.test_examples, args, 'test',
            max_seq_length=args.internal_max_seq_length,
            label_list=self.all_label_list,
            batch_size=args.eval_batch_size,
            tokenizer=tokenizer
        )

        # 外部数据按需加载。默认消融关闭时，不读取数据文件也不构造 DataLoader。
        self._tokenizer = tokenizer
        self.external_train_dataloader = None
        self.external_eval_dataloader = None
        self.external_num_labels = None

    def load_external_data(self, args):
        """仅在外部预训练确实需要执行时构建外部数据加载器。"""
        if self.external_train_dataloader is not None:
            return (
                self.external_train_dataloader,
                self.external_eval_dataloader,
                self.external_num_labels,
            )

        print(f"Loading External Dataset ({args.external_dataset}) for Pre-training...")
        # 外部数据集固定使用 ORIGINAL 策略且不带 speaker 信息。
        # 使用 SimpleNamespace 构造局部 args 副本，避免直接修改全局 args 对象。
        ext_args = types.SimpleNamespace(**vars(args))
        ext_args.input_strategy = 'ORIGINAL'
        ext_args.with_speaker = False

        processor = DatasetProcessor()
        external_data_dir = os.path.join(args.external_data_dir, args.external_dataset)
        external_label_list = processor.get_labels(external_data_dir)
        self.external_num_labels = len(external_label_list)

        external_train_examples = processor.get_examples(external_data_dir, 'train')
        external_eval_examples = processor.get_examples(external_data_dir, 'eval')

        self.external_train_dataloader = self.get_loader(
            external_train_examples, ext_args, 'train',
            max_seq_length=args.external_max_seq_length,
            label_list=external_label_list,
            batch_size=args.pretrain_batch_size,
            tokenizer=self._tokenizer
        )

        self.external_eval_dataloader = self.get_loader(
            external_eval_examples, ext_args, 'eval',
            max_seq_length=args.external_max_seq_length,
            label_list=external_label_list,
            batch_size=args.eval_batch_size,
            tokenizer=self._tokenizer
        )
        print(
            f"Loaded {len(external_train_examples)} external train examples and {len(external_eval_examples)} external eval examples.")
        return (
            self.external_train_dataloader,
            self.external_eval_dataloader,
            self.external_num_labels,
        )

    def get_examples(self, processor, args, mode='train'):
        """按模式获取并划分内部数据样本。"""
        ori_examples = processor.get_examples(self.internal_data_dir, mode)

        if mode == 'train':
            train_labels = np.array([example.label for example in ori_examples])
            train_labeled_ids = []
            if self.known_label_list == []:
                train_labeled_examples = []
                train_unlabeled_examples = copy.deepcopy(ori_examples)
            else:
                for label in self.known_label_list:
                    pos = list(np.where(train_labels == label)[0])
                    num = min(math.ceil(len(pos) * args.labeled_ratio), len(pos))
                    if num == 0:
                        continue
                    train_labeled_ids.extend(random.sample(pos, num))

                train_labeled_examples, train_unlabeled_examples = [], []
                train_labeled_ids = set(train_labeled_ids)
                for idx, example in enumerate(ori_examples):
                    if idx in train_labeled_ids:
                        train_labeled_examples.append(example)
                    else:
                        train_unlabeled_examples.append(example)

            return train_labeled_examples, train_unlabeled_examples

        elif mode == 'eval':
            eval_examples = []
            for example in ori_examples:
                if example.label in self.known_label_list:
                    eval_examples.append(example)
            return eval_examples

        elif mode == 'test':
            return ori_examples

        else:
            raise NotImplementedError(f"Mode {mode} not found")

    def get_semi(self, labeled_examples, unlabeled_examples, args, tokenizer):
        """构建半监督训练所需的张量数据。"""

        if self.n_known_cls > 0:
            labeled_features = convert_examples_to_features(args, labeled_examples, self.known_label_list,
                                                            args.internal_max_seq_length, tokenizer)
            labeled_input_ids = torch.tensor([f.input_ids for f in labeled_features], dtype=torch.long)
            labeled_input_mask = torch.tensor([f.input_mask for f in labeled_features], dtype=torch.long)
            labeled_segment_ids = torch.tensor([f.segment_ids for f in labeled_features], dtype=torch.long)
            labeled_label_ids = torch.tensor([f.label_id for f in labeled_features], dtype=torch.long)
            labeled_special_mask = torch.tensor([f.special_tokens_mask for f in labeled_features], dtype=torch.long)
            labeled_speaker_ids = torch.tensor([f.speaker_id for f in labeled_features], dtype=torch.long)
        else:
            labeled_features = None
            labeled_input_ids = None
            labeled_input_mask = None
            labeled_segment_ids = None
            labeled_label_ids = None
            labeled_special_mask = None
            labeled_speaker_ids = None

        unlabeled_features = convert_examples_to_features(args, unlabeled_examples, self.all_label_list,
                                                          args.internal_max_seq_length, tokenizer)
        unlabeled_input_ids = torch.tensor([f.input_ids for f in unlabeled_features], dtype=torch.long)
        unlabeled_input_mask = torch.tensor([f.input_mask for f in unlabeled_features], dtype=torch.long)
        unlabeled_segment_ids = torch.tensor([f.segment_ids for f in unlabeled_features], dtype=torch.long)
        unlabeled_label_ids = torch.tensor([-1 for f in unlabeled_features], dtype=torch.long)
        unlabeled_special_mask = torch.tensor([f.special_tokens_mask for f in unlabeled_features], dtype=torch.long)
        unlabeled_speaker_ids = torch.tensor([f.speaker_id for f in unlabeled_features], dtype=torch.long)

        if self.n_known_cls > 0:
            if labeled_input_ids is None or labeled_input_mask is None or labeled_segment_ids is None:
                raise ValueError("Labeled tensors must be initialized when known classes exist.")
            if labeled_label_ids is None or labeled_special_mask is None:
                raise ValueError("Labeled labels and masks must be initialized when known classes exist.")
            semi_input_ids = torch.cat([labeled_input_ids, unlabeled_input_ids])
            semi_input_mask = torch.cat([labeled_input_mask, unlabeled_input_mask])
            semi_segment_ids = torch.cat([labeled_segment_ids, unlabeled_segment_ids])
            semi_label_ids = torch.cat([labeled_label_ids, unlabeled_label_ids])
            semi_special_mask = torch.cat([labeled_special_mask, unlabeled_special_mask])
            semi_speaker_ids = torch.cat([labeled_speaker_ids, unlabeled_speaker_ids])

        else:
            semi_input_ids = unlabeled_input_ids
            semi_input_mask = unlabeled_input_mask
            semi_segment_ids = unlabeled_segment_ids
            semi_label_ids = unlabeled_label_ids
            semi_special_mask = unlabeled_special_mask
            semi_speaker_ids = unlabeled_speaker_ids

        return (
            semi_input_ids,
            semi_input_mask,
            semi_segment_ids,
            semi_label_ids,
            semi_special_mask,
            semi_speaker_ids,
        )

    def get_semi_loader(
        self,
        semi_input_ids,
        semi_input_mask,
        semi_segment_ids,
        semi_label_ids,
        semi_special_mask,
        semi_speaker_ids,
        args,
    ):
        """构建顺序遍历的半监督数据加载器。"""
        indices = torch.arange(len(semi_input_ids), dtype=torch.long)
        semi_data = TensorDataset(
            semi_input_ids,
            semi_input_mask,
            semi_segment_ids,
            semi_label_ids,
            semi_special_mask,
            indices,
            semi_speaker_ids,
        )
        semi_sampler = SequentialSampler(semi_data)
        semi_dataloader = DataLoader(semi_data, sampler=semi_sampler, batch_size=args.train_batch_size)

        return semi_data, semi_dataloader

    def get_semi_train_loader(
        self,
        semi_input_ids,
        semi_input_mask,
        semi_segment_ids,
        semi_label_ids,
        semi_special_mask,
        semi_speaker_ids,
        args,
        batch_size=None,
    ):
        """构建训练阶段使用的半监督数据加载器。"""
        indices = torch.arange(len(semi_input_ids), dtype=torch.long)
        semi_data = TensorDataset(
            semi_input_ids,
            semi_input_mask,
            semi_segment_ids,
            semi_label_ids,
            semi_special_mask,
            indices,
            semi_speaker_ids,
        )
        batch_size = batch_size or args.train_batch_size

        if is_distributed() and args.distributed:
            sampler = DistributedSampler(semi_data, shuffle=True)
        else:
            sampler = RandomSampler(semi_data)

        return DataLoader(semi_data, sampler=sampler, batch_size=batch_size)

    def get_loader(self, examples, args, mode, max_seq_length, label_list, batch_size, tokenizer):
        """将样本转换为指定模式的数据加载器。"""

        # 特征转换
        features = convert_examples_to_features(args, examples, label_list, max_seq_length, tokenizer)

        input_ids = torch.tensor([f.input_ids for f in features], dtype=torch.long)
        input_mask = torch.tensor([f.input_mask for f in features], dtype=torch.long)
        segment_ids = torch.tensor([f.segment_ids for f in features], dtype=torch.long)
        label_ids = torch.tensor([f.label_id for f in features], dtype=torch.long)
        special_tokens_mask = torch.tensor([f.special_tokens_mask for f in features], dtype=torch.long)
        indices = torch.arange(len(features), dtype=torch.long)
        speaker_ids = torch.tensor([feature.speaker_id for feature in features], dtype=torch.long)
        data = TensorDataset(
            input_ids,
            input_mask,
            segment_ids,
            label_ids,
            special_tokens_mask,
            indices,
            speaker_ids,
        )

        if mode == 'train':
            if is_distributed() and args.distributed:
                sampler = DistributedSampler(data, shuffle=True)
            else:
                sampler = RandomSampler(data)
            dataloader = DataLoader(data, sampler=sampler, batch_size=batch_size)
        elif mode in ["eval", "test", "full"]:
            sampler = SequentialSampler(data)
            dataloader = DataLoader(data, sampler=sampler, batch_size=batch_size)
        else:
            raise NotImplementedError(f"Mode {mode} not found")

        return dataloader

    def set_epoch(self, epoch):
        """为支持分布式采样的加载器同步轮次。"""
        train_loaders = [
            self.train_labeled_dataloader,
            self.train_distillation_dataloader,
            self.train_semi_pretrain_dataloader,
            self.train_semi_train_dataloader,
            self.external_train_dataloader,
        ]
        for loader in train_loaders:
            if loader is not None and hasattr(loader.sampler, "set_epoch"):
                loader.sampler.set_epoch(epoch)


class InputExample(object):
    """单条训练/测试样本的结构化表示。"""

    def __init__(
        self,
        guid,
        speaker,
        text_pre,
        text_a,
        text_next,
        text_b=None,
        label=None,
        speaker_pre=None,
        speaker_next=None,
        dialogue_id=None,
        turn_id=None,
    ):
        """构造单条输入样本。

        参数说明：
            guid: 样本唯一标识。
            speaker: 当前话语的说话者。
            text_pre: 前一句内容。
            text_a: 当前句内容。
            text_next: 后一句内容。
            text_b: 可选的第二句文本。
            label: 标签字符串。
            speaker_pre: 前一句说话者。
            speaker_next: 后一句说话者。
        """
        self.guid = guid
        self.speaker = speaker
        self.speaker_pre = speaker_pre
        self.speaker_next = speaker_next
        self.text_pre = text_pre
        self.text_a = text_a
        self.text_next = text_next
        self.text_b = text_b
        self.label = label
        self.dialogue_id = dialogue_id
        self.turn_id = turn_id


class InputFeatures(object):
    """单条样本转换后的特征表示。"""

    def __init__(self, input_ids, input_mask, segment_ids, label_id, special_tokens_mask, speaker_id=0):
        """保存模型输入所需的各项特征。"""
        self.input_ids = input_ids
        self.input_mask = input_mask
        self.segment_ids = segment_ids
        self.label_id = label_id
        self.special_tokens_mask = special_tokens_mask
        self.speaker_id = int(speaker_id)


class DataProcessor(object):
    """序列分类数据集处理器基类。"""
    @classmethod
    def _read_tsv(cls, input_file, quotechar=None):
        """读取 TSV 格式数据文件。"""
        with open(input_file, "r") as f:
            reader = csv.reader(f, delimiter="\t", quotechar=quotechar)
            lines = []
            for line in reader:
                line = [l.lower() for l in line]
                lines.append(line)
            return lines

class DatasetProcessor(DataProcessor):

    def get_examples(self, data_dir, mode):
        """按数据划分读取原始样本。"""
        if mode == 'train':
            return self._create_examples(
                self._read_tsv(os.path.join(data_dir, "train.tsv")), "train")
        elif mode == 'eval':
            return self._create_examples(
                self._read_tsv(os.path.join(data_dir, "dev.tsv")), "train")
        elif mode == 'test':
            return self._create_examples(
                self._read_tsv(os.path.join(data_dir, "test.tsv")), "test")
        else:
            raise NotImplementedError(f"Mode {mode} not found")

    def get_labels(self, data_dir):
        """读取并返回数据集中的有效标签集合。"""
        # 空字符串 '' 对应 TSV 中的空白分隔行，需同步过滤，否则会引入噪声类别。
        ignore_labels = {'none', 'non-english', '0.0', '0', ''}

        labels = []
        docs = os.listdir(data_dir)

        if "train.tsv" in docs:
            lines = self._read_tsv(os.path.join(data_dir, "train.tsv"))
            header = [str(value).strip().lower() for value in lines[0]] if lines else []
            label_index = header.index("label") if "label" in header else None
            for i in range(1, len(lines)):
                line = lines[i]
                if len(line) < 2: continue
                if label_index is not None and label_index < len(line):
                    label = line[label_index]
                elif len(line) >= 3:
                    label = line[2]
                else:
                    label = line[1]
                label_clean = str(label).lower().strip()
                if label_clean not in ignore_labels:
                    labels.append(label_clean)
            labels = _sort_labels(np.unique(np.array(labels)).tolist())
        elif "dataset.json" in docs:
            with open(os.path.join(data_dir, "dataset.json"), 'r') as f:
                dataset = json.load(f)
                dataset = dataset[list(dataset.keys())[0]]
            labels = []
            for dom in dataset:
                for ind, data in enumerate(dataset[dom]):
                    label = data[1][0]
                    clean_label = str(label).lower().strip()
                    if clean_label not in ignore_labels:
                        labels.append(clean_label)
            labels = _sort_labels(np.unique(np.array(labels)).tolist())
        return labels

    def _create_examples(self, lines, set_type):
        """构造训练、验证或测试样本。"""
        if not lines:
            return []

        header = [str(value).strip().lower() for value in lines[0]]
        header_index = {name: idx for idx, name in enumerate(header)}
        speaker_idx = header_index.get("speaker", 0)
        text_idx = header_index.get("text", 1 if len(header) > 1 else 0)
        label_idx = header_index.get("label", 2 if len(header) > 2 else 1)
        dialogue_idx = next(
            (
                header_index[name]
                for name in ("dialogue_id", "conversation_id", "transcript_id", "dialog_id")
                if name in header_index
            ),
            None,
        )

        def parse_line(line):
            if not line or max(speaker_idx, text_idx, label_idx) >= len(line):
                return None
            return {
                "speaker": line[speaker_idx],
                "text": line[text_idx],
                "label": str(line[label_idx]).lower().strip(),
                "dialogue": (
                    str(line[dialogue_idx]).strip()
                    if dialogue_idx is not None and dialogue_idx < len(line)
                    else None
                ),
            }

        # When no explicit conversation id exists, blank separator rows define
        # transcript boundaries.  Target rows may be filtered later, but their
        # raw label-0 neighbours remain available as context.
        parsed = [None] * len(lines)
        inferred_dialogue = 0
        inferred_turn = 0
        for raw_index in range(1, len(lines)):
            fields = parse_line(lines[raw_index])
            if fields is None or fields["label"] == "":
                inferred_dialogue += 1
                inferred_turn = 0
                continue
            fields["dialogue"] = fields["dialogue"] or f"{set_type}-{inferred_dialogue}"
            fields["turn"] = inferred_turn
            inferred_turn += 1
            parsed[raw_index] = fields

        examples = []
        for i in range(1, len(lines)):
            current = parsed[i]
            if current is None:
                continue

            guid = "%s-%s" % (set_type, i)
            speaker = current["speaker"] or "unk"
            text_a = current["text"]
            label = current["label"]
            # 空字符串对应 TSV 中的空白分隔行，需与 get_labels 保持一致同步过滤。
            if label in {'none', 'non-english', '0.0', '0', ''}:
                continue

            text_pre = None
            speaker_pre = None
            text_next = None
            speaker_next = None

            if i > 1:
                previous = parsed[i - 1]
                if previous is not None and previous["dialogue"] == current["dialogue"]:
                    speaker_pre = previous["speaker"] or "unk"
                    text_pre = previous["text"]

            if i < len(lines) - 1:
                following = parsed[i + 1]
                if following is not None and following["dialogue"] == current["dialogue"]:
                    speaker_next = following["speaker"] or "unk"
                    text_next = following["text"]

            examples.append(
                InputExample(
                    guid=guid,
                    speaker=speaker,
                    text_pre=text_pre,
                    text_a=text_a,
                    text_next=text_next,
                    text_b=None,
                    label=label,
                    speaker_pre=speaker_pre,
                    speaker_next=speaker_next,
                    dialogue_id=current["dialogue"],
                    turn_id=current["turn"],
                ))

        return examples


def _truncate_seq_context(tokens_prev, tokens_curr, tokens_next, max_length):
    """
    截断逻辑：
    1. 优先完全保留 tokens_curr (当前句)。
    2. 如果 tokens_curr 本身就超过 max_length，则截断 tokens_curr。
    3. 如果加上前后句超过 max_length，则交替截断前一句和后一句，
       通常截断离当前句最远的部分（即前一句的头部和后一句的尾部）。
    """
    if len(tokens_curr) > max_length:
        tokens_curr[:] = tokens_curr[:max_length]
        tokens_prev[:] = []
        tokens_next[:] = []
        return
    while True:
        total_length = len(tokens_prev) + len(tokens_curr) + len(tokens_next)
        if total_length <= max_length:
            break
        if len(tokens_prev) == 0 and len(tokens_next) == 0:
            break
        if len(tokens_prev) > len(tokens_next):
            tokens_prev.pop(0)
        else:
            tokens_next.pop()

def convert_examples_to_features(args, examples, label_list, max_seq_length, tokenizer):
    """将原始样本转换为模型可直接使用的特征列表。"""
    label_map = {}
    for i, label in enumerate(label_list):
        label_map[label] = i

    features = []
    for (ex_index, example) in enumerate(examples):
        tokens_a = tokenizer.tokenize(example.text_a)
        tokens = []
        segment_ids = []
        special_tokens_mask = []
        if args.input_strategy == "CONTEXT":
            tokens_prev = tokenizer.tokenize(example.text_pre) if hasattr(example, 'text_pre') and example.text_pre else []
            tokens_next = tokenizer.tokenize(example.text_next) if hasattr(example, 'text_next') and example.text_next else []
        # 基础结构为 [CLS]、前句 [SEP]、当前句 [SEP]、后句 [SEP]、尾部 [SEP]。
        # 若启用说话者信息，则在当前句、前句、后句前分别拼接各自的说话者标记。
            if args.with_speaker:
                tokens_a = ["[", example.speaker, "]"] + tokens_a
                if tokens_prev and hasattr(example, 'speaker_pre') and example.speaker_pre:
                    tokens_prev = ["[", example.speaker_pre, "]"] + tokens_prev
                if tokens_next and hasattr(example, 'speaker_next') and example.speaker_next:
                    tokens_next = ["[", example.speaker_next, "]"] + tokens_next

            _truncate_seq_context(tokens_prev, tokens_a, tokens_next, max_seq_length - 4)
            # 前一句
            tokens.append("[CLS]")
            segment_ids.append(0)
            special_tokens_mask.extend([1])
            if tokens_prev:
                tokens.extend(tokens_prev)
            tokens.append("[SEP]")
            segment_ids.extend([0] * (len(tokens_prev) +1))
            special_tokens_mask.extend([0] * len(tokens_prev) + [1])

            # 当前句
            tokens.extend(tokens_a)
            tokens.append("[SEP]")
            segment_ids.extend([1] * (len(tokens_a) + 1))
            special_tokens_mask.extend([0] * len(tokens_a) + [1])
            # 后一句
            if tokens_next:
                tokens.extend(tokens_next)
            tokens.append("[SEP]")
            segment_ids.extend([0] * (len(tokens_next) + 1))
            special_tokens_mask.extend([0] * len(tokens_next) + [1])

        elif args.input_strategy == "ORIGINAL":
            if args.with_speaker:
                tokens_a = ["[" ,example.speaker, "]"] + tokens_a
            tokens_b = None
            if example.text_b:
                tokens_b = tokenizer.tokenize(example.text_b)
                _truncate_seq_pair(tokens_a, tokens_b, max_seq_length - 3)
            else:
                if len(tokens_a) > max_seq_length - 2:
                    tokens_a = tokens_a[:(max_seq_length - 2)]

        # BERT 输入约定如下：
        # (a) 句对输入：
        #  tokens:   [CLS] is this jack ##son ##ville ? [SEP] no it is not . [SEP]
        #  type_ids: 0   0  0    0    0     0       0 0    1  1  1  1   1 1
        # (b) 单句输入：
        #  tokens:   [CLS] the dog is hairy . [SEP]
        #  type_ids: 0   0   0   0  0     0 0
        #
        # 其中 type_ids 用来区分第一段和第二段文本。`type=0` 与 `type=1`
        # 的嵌入会在预训练中学习，并与词向量及位置向量相加。虽然 [SEP]
        # 已经能够分隔不同序列，但显式区分段落有助于模型学习序列概念。
        #
        # 在分类任务中，通常使用 [CLS] 对应位置的向量作为整句表示。
            tokens = ["[CLS]"] + tokens_a + ["[SEP]"]
            segment_ids = [0] * len(tokens)
            special_tokens_mask.extend([1] + [0] * len(tokens_a) + [1])

            if tokens_b:
                tokens += tokens_b + ["[SEP]"]
                segment_ids += [1] * (len(tokens_b) + 1)
                special_tokens_mask.extend( [0] * len(tokens_b) + [1])

        input_ids = tokenizer.convert_tokens_to_ids(tokens)

        # 掩码中 1 表示真实词元，0 表示补齐位置；模型只关注真实词元。
        input_mask = [1] * len(input_ids)
        padding_length = max_seq_length - len(input_ids)

        # 将序列补齐到固定长度。
        padding = [0] * padding_length
        input_ids += padding
        input_mask += padding
        segment_ids += padding

        special_tokens_mask += [1] * padding_length

        assert len(input_ids) == max_seq_length
        assert len(input_mask) == max_seq_length
        assert len(segment_ids) == max_seq_length
        label_id = label_map[example.label]
        features.append(
            InputFeatures(input_ids=input_ids,
                          input_mask=input_mask,
                          segment_ids=segment_ids,
                          label_id=label_id,
                          special_tokens_mask=special_tokens_mask,
                          speaker_id=(
                              {
                                  "t": 1,
                                  "teacher": 1,
                                  "s": 2,
                                  "student": 2,
                              }.get(
                                  str(getattr(example, "speaker", "")).lower(),
                                  0,
                              )
                              if bool(int(getattr(args, "with_speaker", 0)))
                              else 0
                          )))
    return features

def _truncate_seq_pair(tokens_a, tokens_b, max_length):
    """原地截断句对，使总长度不超过最大限制。"""
    # 这里采用简单启发式：总是从较长的序列里逐个删词元。
    # 这样通常比按比例同时截断更合理，因为短序列中的每个词元
    # 往往承载更高的信息密度。
    while True:
        total_length = len(tokens_a) + len(tokens_b)
        if total_length <= max_length:
            break
        if len(tokens_a) > len(tokens_b):
            tokens_a.pop(0)  # 对话场景下优先保留后部词元。
        else:
            tokens_b.pop()
