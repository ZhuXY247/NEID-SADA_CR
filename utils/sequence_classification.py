import warnings
from typing import Dict, List, Optional, Tuple, Union

import torch
from captum.attr import visualization as viz
from torch.nn.modules.sparse import Embedding
from transformers import PreTrainedModel, PreTrainedTokenizer
from transformers_interpret import BaseExplainer, LIGAttributions
from transformers_interpret.errors import AttributionTypeNotSupportedError, InputIdsNotCalculatedError

SUPPORTED_ATTRIBUTION_TYPES = ["lig"]


class SequenceClassificationExplainer(BaseExplainer):
    """
    Explainer for explaining attributions for models of type
    `{MODEL_NAME}ForSequenceClassification` from the Transformers package.

    Calculates attribution for `text` using the given model
    and tokenizer.

    Attributions can be forced along the axis of a particular output index or class name.
    To do this provide either a valid `index` for the class label's output or if the outputs
    have provided labels you can pass a `class_name`.

    This explainer also allows for attributions with respect to a particlar embedding type.
    This can be selected by passing a `embedding_type`. The default value is `0` which
    is for word_embeddings, if `1` is passed then attributions are w.r.t to position_embeddings.
    If a model does not take position ids in its forward method (distilbert) a warning will
    occur and the default word_embeddings will be chosen instead.

    """

    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        attribution_type: str = "lig",
        custom_labels: Optional[List[str]] = None,
    ):
        """
        Args:
            model (PreTrainedModel): Pretrained huggingface Sequence Classification model.
            tokenizer (PreTrainedTokenizer): Pretrained huggingface tokenizer
            attribution_type (str, optional): The attribution method to calculate on. Defaults to "lig".
            custom_labels (List[str], optional): Applies custom labels to label2id and id2label configs.
                                                 Labels must be same length as the base model configs' labels.
                                                 Labels and ids are applied index-wise. Defaults to None.

        Raises:
            AttributionTypeNotSupportedError:
        """
        super().__init__(model, tokenizer)
        if attribution_type not in SUPPORTED_ATTRIBUTION_TYPES:
            raise AttributionTypeNotSupportedError(
                f"""Attribution type '{attribution_type}' is not supported.
                Supported types are {SUPPORTED_ATTRIBUTION_TYPES}"""
            )
        self.attribution_type = attribution_type

        if custom_labels is not None:
            if len(custom_labels) != len(model.config.label2id):
                raise ValueError(
                    f"""`custom_labels` size '{len(custom_labels)}' should match pretrained model's label2id size
                    '{len(model.config.label2id)}'"""
                )

            self.id2label, self.label2id = self._get_id2label_and_label2id_dict(custom_labels)
        else:
            self.label2id = model.config.label2id
            self.id2label = model.config.id2label

        self.attributions: Union[None, LIGAttributions] = None
        self.input_ids: torch.Tensor = torch.Tensor()

        self._single_node_output = False

        self.internal_batch_size = None
        self.n_steps = 50
        self.contrast_index = None

    @staticmethod
    def _get_id2label_and_label2id_dict(
        labels: List[str],
    ) -> Tuple[Dict[int, str], Dict[str, int]]:
        """根据标签列表构建双向标签映射。"""
        id2label: Dict[int, str] = dict()
        label2id: Dict[str, int] = dict()
        for idx, label in enumerate(labels):
            id2label[idx] = label
            label2id[label] = idx

        return id2label, label2id

    def encode(self, text: str = None) -> list:
        """将文本编码为 token id 列表。"""
        return self.tokenizer.encode(text, add_special_tokens=False)

    def decode(self, input_ids: torch.Tensor) -> list:
        "Decode 'input_ids' to string using tokenizer"
        return self.tokenizer.convert_ids_to_tokens(input_ids[0])

    @property
    def predicted_class_index(self) -> int:
        "Returns predicted class index (int) for model with last calculated `input_ids`"
        if len(self.input_ids) > 0:
            model_inputs = {"input_ids": self.input_ids}
            for name in ("attention_mask", "token_type_ids", "position_ids"):
                value = getattr(self, name, None)
                if value is not None:
                    model_inputs[name] = value
            # Visualization and predicted-target attribution must use the same
            # exact segment/mask tensors as the IG forward path.
            preds = self.model(**model_inputs)[0]
            self.pred_class = torch.argmax(torch.softmax(preds, dim=0)[0])
            return torch.argmax(torch.softmax(preds, dim=1)[0]).cpu().detach().numpy()

        else:
            raise InputIdsNotCalculatedError("input_ids have not been created yet.`")

    @property
    def predicted_class_name(self):
        "Returns predicted class name (str) for model with last calculated `input_ids`"
        try:
            index = self.predicted_class_index
            return self.id2label[int(index)]
        except Exception:
            return self.predicted_class_index

    @property
    def word_attributions(self) -> list:
        "Returns the word attributions for model and the text provided. Raises error if attributions not calculated."
        if self.attributions is not None:
            return self.attributions.word_attributions
        else:
            raise ValueError("Attributions have not yet been calculated. Please call the explainer on text first.")

    def visualize(self, html_filepath: str = None, true_class: str = None):
        """
        Visualizes word attributions. If in a notebook table will be displayed inline.

        Otherwise pass a valid path to `html_filepath` and the visualization will be saved
        as a html file.

        If the true class is known for the text that can be passed to `true_class`

        """
        tokens = [token.replace("Ġ", "") for token in self.decode(self.input_ids)]
        attr_class = self.id2label[self.selected_index]

        if self._single_node_output:
            if true_class is None:
                true_class = round(float(self.pred_probs))
            predicted_class = round(float(self.pred_probs))
            attr_class = round(float(self.pred_probs))

        else:
            if true_class is None:
                true_class = self.selected_index
            predicted_class = self.predicted_class_name

        score_viz = self.attributions.visualize_attributions(  # type: ignore
            self.pred_probs,
            predicted_class,
            true_class,
            attr_class,
            tokens,
        )
        html = viz.visualize_text([score_viz])

        if html_filepath:
            if not html_filepath.endswith(".html"):
                html_filepath = html_filepath + ".html"
            with open(html_filepath, "w") as html_file:
                html_file.write(html.data)
        return html

    def _forward(  # type: ignore
        self,
        input_ids: torch.Tensor,
        token_type_ids=None,
        position_ids: torch.Tensor = None,
        attention_mask: torch.Tensor = None,
    ):
        """执行解释器使用的前向计算。"""

        preds = self._get_preds(input_ids, token_type_ids, position_ids, attention_mask)
        preds = preds[0]

        # if it is a single output node
        if len(preds[0]) == 1:
            self._single_node_output = True
            self.pred_probs = torch.sigmoid(preds)[0][0]
            return torch.sigmoid(preds)[:, :]

        self.pred_probs = torch.softmax(preds, dim=1)[0][self.selected_index]
        if self.contrast_index is not None:
            return preds[:, self.selected_index] - preds[:, int(self.contrast_index)]
        return torch.softmax(preds, dim=1)[:, self.selected_index]

    def _calculate_attributions(
        self,
        embeddings: Embedding,
        index: int = None,
        class_name: str = None,
        contrast_index: int = None,
    ):  # type: ignore
        """计算单文本输入的归因结果。"""
        (
            self.input_ids,
            self.ref_input_ids,
            self.sep_idx,
        ) = self._make_input_reference_pair(self.text)

        (
            self.position_ids,
            self.ref_position_ids,
        ) = self._make_input_reference_position_id_pair(self.input_ids)

        (
            self.token_type_ids,
            self.ref_token_type_ids,
        ) = self._make_input_reference_token_type_pair(self.input_ids, self.sep_idx)

        self.attention_mask = self._make_attention_mask(self.input_ids)

        if index is not None:
            self.selected_index = index
        elif class_name is not None:
            if class_name in self.label2id.keys():
                self.selected_index = int(self.label2id[class_name])
            else:
                s = f"'{class_name}' is not found in self.label2id keys."
                s += "Defaulting to predicted index instead."
                warnings.warn(s)
                self.selected_index = int(self.predicted_class_index)
        else:
            self.selected_index = int(self.predicted_class_index)
        self.contrast_index = contrast_index

        reference_tokens = [token.replace("Ġ", "") for token in self.decode(self.input_ids)]
        lig = LIGAttributions(
            custom_forward=self._forward,
            embeddings=embeddings,
            tokens=reference_tokens,
            input_ids=self.input_ids,
            ref_input_ids=self.ref_input_ids,
            sep_id=self.sep_idx,
            attention_mask=self.attention_mask,
            position_ids=self.position_ids,
            ref_position_ids=self.ref_position_ids,
            token_type_ids=self.token_type_ids,
            ref_token_type_ids=self.ref_token_type_ids,
            internal_batch_size=self.internal_batch_size,
            n_steps=self.n_steps,
        )

        lig.summarize()
        self.attributions = lig

    def _run(
        self,
        text: str,
        index: int = None,
        class_name: str = None,
        contrast_index: int = None,
        embedding_type: int = None,
    ) -> list:  # type: ignore
        """运行单文本解释流程并返回归因。"""
        if embedding_type is None:
            embeddings = self.word_embeddings
        else:
            if embedding_type == 0:
                embeddings = self.word_embeddings
            elif embedding_type == 1:
                if self.accepts_position_ids and self.position_embeddings is not None:
                    embeddings = self.position_embeddings
                else:
                    warnings.warn(
                        "This model doesn't support position embeddings for attributions. Defaulting to word embeddings"
                    )
                    embeddings = self.word_embeddings
            else:
                embeddings = self.word_embeddings

        self.text = self._clean_text(text)

        self._calculate_attributions(
            embeddings=embeddings,
            index=index,
            class_name=class_name,
            contrast_index=contrast_index,
        )
        return self.word_attributions  # type: ignore

    def explain_tokenized(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: torch.Tensor,
        special_tokens_mask: torch.Tensor,
        protected_tokens_mask: torch.Tensor = None,
        index: int = None,
        class_name: str = None,
        contrast_index: int = None,
        embedding_type: int = 0,
        internal_batch_size: int = None,
        n_steps: int = None,
    ) -> list:
        """Explain the exact dataloader token sequence without re-tokenizing.

        CONTEXT inputs contain internal ``[SEP]`` tokens and a custom 0-1-0
        segment layout.  Decoding them to text and tokenizing again can change
        both positions and segments, so teacher masks must be derived directly
        from the tensors that they supervise.
        """
        if n_steps:
            self.n_steps = n_steps
        if internal_batch_size:
            self.internal_batch_size = internal_batch_size

        tensors = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "token_type_ids": token_type_ids,
            "special_tokens_mask": special_tokens_mask,
        }
        normalized = {}
        for name, value in tensors.items():
            value = torch.as_tensor(value, device=self.device, dtype=torch.long)
            if value.ndim == 1:
                value = value.unsqueeze(0)
            if value.ndim != 2 or value.size(0) != 1:
                raise ValueError(f"{name} must describe exactly one token sequence.")
            normalized[name] = value
        lengths = {value.size(1) for value in normalized.values()}
        if len(lengths) != 1:
            raise ValueError("Tokenized attribution tensors must have equal lengths.")
        if not bool(normalized["attention_mask"].bool().all()):
            raise ValueError(
                "explain_tokenized expects padding to be removed before attribution."
            )

        self.input_ids = normalized["input_ids"]
        self.attention_mask = normalized["attention_mask"]
        self.token_type_ids = normalized["token_type_ids"]
        special_mask = normalized["special_tokens_mask"].bool()
        if protected_tokens_mask is None:
            protected_mask = torch.zeros_like(special_mask)
        else:
            protected_mask = torch.as_tensor(
                protected_tokens_mask,
                device=self.device,
                dtype=torch.long,
            )
            if protected_mask.ndim == 1:
                protected_mask = protected_mask.unsqueeze(0)
            if protected_mask.shape != special_mask.shape:
                raise ValueError(
                    "protected_tokens_mask must match special_tokens_mask."
                )
            protected_mask = protected_mask.bool()
        mask_token_id = getattr(self.tokenizer, "mask_token_id", None)
        if mask_token_id is None:
            raise ValueError(
                "SADA attribution requires a tokenizer with a [MASK] token."
            )
        # IG now follows the exact intervention used by Stage 3: ordinary
        # tokens travel from [MASK] to the observed token, while every special
        # token ([CLS], every internal [SEP], etc.) remains unchanged.
        self.ref_input_ids = self.build_mask_reference(
            self.input_ids,
            special_mask | protected_mask,
            int(mask_token_id),
        )
        self.ref_token_type_ids = self.token_type_ids.clone()
        self.sep_idx = 0
        (
            self.position_ids,
            self.ref_position_ids,
        ) = self._make_input_reference_position_id_pair(self.input_ids)

        if index is not None:
            self.selected_index = int(index)
        elif class_name is not None and class_name in self.label2id:
            self.selected_index = int(self.label2id[class_name])
        elif class_name is not None:
            warnings.warn(
                f"'{class_name}' is not found in self.label2id keys. "
                "Defaulting to predicted index instead."
            )
            with torch.no_grad():
                self.selected_index = int(self.predicted_class_index)
        else:
            with torch.no_grad():
                self.selected_index = int(self.predicted_class_index)
        self.contrast_index = contrast_index

        if embedding_type == 1:
            if self.accepts_position_ids and self.position_embeddings is not None:
                embeddings = self.position_embeddings
            else:
                warnings.warn(
                    "This model doesn't support position embeddings for attributions. "
                    "Defaulting to word embeddings"
                )
                embeddings = self.word_embeddings
        else:
            embeddings = self.word_embeddings

        reference_tokens = [
            token.replace("Ġ", "") for token in self.decode(self.input_ids)
        ]
        lig = LIGAttributions(
            custom_forward=self._forward,
            embeddings=embeddings,
            tokens=reference_tokens,
            input_ids=self.input_ids,
            ref_input_ids=self.ref_input_ids,
            sep_id=self.sep_idx,
            attention_mask=self.attention_mask,
            position_ids=self.position_ids,
            ref_position_ids=self.ref_position_ids,
            token_type_ids=self.token_type_ids,
            ref_token_type_ids=self.ref_token_type_ids,
            internal_batch_size=self.internal_batch_size,
            n_steps=self.n_steps,
        )
        lig.summarize()
        self.attributions = lig
        return self.word_attributions

    @staticmethod
    def build_mask_reference(input_ids, special_tokens_mask, mask_token_id):
        """Replace only ordinary tokens by ``[MASK]`` for tokenized IG."""
        input_ids = torch.as_tensor(input_ids)
        special_tokens_mask = torch.as_tensor(
            special_tokens_mask, device=input_ids.device, dtype=torch.bool
        )
        if input_ids.shape != special_tokens_mask.shape:
            raise ValueError("input_ids and special_tokens_mask must have equal shapes.")
        return torch.where(
            special_tokens_mask,
            input_ids,
            torch.full_like(input_ids, int(mask_token_id)),
        )

    def __call__(
        self,
        text: str,
        index: int = None,
        class_name: str = None,
        contrast_index: int = None,
        embedding_type: int = 0,
        internal_batch_size: int = None,
        n_steps: int = None,
    ) -> list:
        """
        Calculates attribution for `text` using the model
        and tokenizer given in the constructor.

        Attributions can be forced along the axis of a particular output index or class name.
        To do this provide either a valid `index` for the class label's output or if the outputs
        have provided labels you can pass a `class_name`.

        This explainer also allows for attributions with respect to a particular embedding type.
        This can be selected by passing a `embedding_type`. The default value is `0` which
        is for word_embeddings, if `1` is passed then attributions are w.r.t to position_embeddings.
        If a model does not take position ids in its forward method (distilbert) a warning will
        occur and the default word_embeddings will be chosen instead.

        Args:
            text (str): Text to provide attributions for.
            index (int, optional): Optional output index to provide attributions for. Defaults to None.
            class_name (str, optional): Optional output class name to provide attributions for. Defaults to None.
            embedding_type (int, optional): The embedding type word(0) or position(1) to calculate attributions for. Defaults to 0.
            internal_batch_size (int, optional): Divides total #steps * #examples
                data points into chunks of size at most internal_batch_size,
                which are computed (forward / backward passes)
                sequentially. If internal_batch_size is None, then all evaluations are
                processed in one batch.
            n_steps (int, optional): The number of steps used by the approximation
                method. Default: 50.
        Returns:
            list: List of tuples containing words and their associated attribution scores.
        """

        if n_steps:
            self.n_steps = n_steps
        if internal_batch_size:
            self.internal_batch_size = internal_batch_size
        return self._run(
            text,
            index,
            class_name,
            contrast_index=contrast_index,
            embedding_type=embedding_type,
        )

    def __str__(self):
        """返回解释器的字符串表示。"""
        s = f"{self.__class__.__name__}("
        s += f"\n\tmodel={self.model.__class__.__name__},"
        s += f"\n\ttokenizer={self.tokenizer.__class__.__name__},"
        s += f"\n\tattribution_type='{self.attribution_type}',"
        s += ")"

        return s




class TripletSequenceClassificationExplainer(SequenceClassificationExplainer):
    """
    专门处理三段式输入的解释器：Prev (Context) + Curr (Target) + Next (Context)
    适配 0-1-0 的 Segment ID 策略。
    """

    def _make_input_reference_pair(
            self, text_prev: str, text_curr: str, text_next: str
    ) -> Tuple[torch.Tensor, torch.Tensor, int]:
        """构造三段式输入与参考输入。"""

        # 1. 分别 Tokenize，不带特殊 Token
        t_prev_ids = self.tokenizer.encode(text_prev, add_special_tokens=False)
        t_curr_ids = self.tokenizer.encode(text_curr, add_special_tokens=False)
        t_next_ids = self.tokenizer.encode(text_next, add_special_tokens=False)

        # 2. 构建 input_ids
        # 结构: [CLS] Prev [SEP] Curr [SEP] Next [SEP]
        input_ids = (
                [self.cls_token_id]
                + t_prev_ids + [self.sep_token_id]
                + t_curr_ids + [self.sep_token_id]
                + t_next_ids + [self.sep_token_id]
        )

        # 3. 构建 ref_input_ids (Baseline)
        # 保留所有的 [CLS] 和 [SEP]，其他位置用 ref_token_id (通常是 pad) 填充
        ref_input_ids = (
                [self.cls_token_id]
                + [self.ref_token_id] * len(t_prev_ids) + [self.sep_token_id]
                + [self.ref_token_id] * len(t_curr_ids) + [self.sep_token_id]
                + [self.ref_token_id] * len(t_next_ids) + [self.sep_token_id]
        )

        return (
            torch.tensor([input_ids], device=self.device),
            torch.tensor([ref_input_ids], device=self.device),
            0,  # sep_idx 在这里不重要，因为我们会手动构建 token_type_ids
        )

    def _calculate_attributions(
            self,
            embeddings: Embedding,
            index: int = None,
            class_name: str = None,
            contrast_index: int = None,
            flip_sign: bool = False,
    ):  # type: ignore
        """计算三段式输入的归因结果。"""
        # 1. 生成输入和基准
        (
            self.input_ids,
            self.ref_input_ids,
            self.sep_idx,
        ) = self._make_input_reference_pair(self.text_prev, self.text_curr, self.text_next)

        # 2. 生成 Position IDs (通常自动生成即可)
        (
            self.position_ids,
            self.ref_position_ids,
        ) = self._make_input_reference_position_id_pair(self.input_ids)

        # 3. 【核心修改】手动构建 0-1-0 的 Token Type IDs
        # 必须与 dataloader.py 中的逻辑完全一致
        t_prev_len = len(self.tokenizer.encode(self.text_prev, add_special_tokens=False))
        t_curr_len = len(self.tokenizer.encode(self.text_curr, add_special_tokens=False))
        t_next_len = len(self.tokenizer.encode(self.text_next, add_special_tokens=False))

        # Part 1 (Prev): [CLS] ... [SEP] -> ID 0
        seg_prev = [0] * (1 + t_prev_len + 1)
        # Part 2 (Curr): ... [SEP] -> ID 1
        seg_curr = [1] * (t_curr_len + 1)
        # Part 3 (Next): ... [SEP] -> ID 0
        seg_next = [0] * (t_next_len + 1)

        token_type_ids_list = seg_prev + seg_curr + seg_next

        self.token_type_ids = torch.tensor([token_type_ids_list], device=self.device)
        self.ref_token_type_ids = torch.tensor([token_type_ids_list], device=self.device)

        # 4. Attention Mask (全 1)
        self.attention_mask = self._make_attention_mask(self.input_ids)

        # 5. 确定目标类别 Index
        if index is not None:
            self.selected_index = index
        elif class_name is not None:
            if class_name in self.label2id.keys():
                self.selected_index = int(self.label2id[class_name])
            else:
                s = f"'{class_name}' is not found in self.label2id keys."
                s += "Defaulting to predicted index instead."
                warnings.warn(s)
                self.selected_index = int(self.predicted_class_index)
        else:
            self.selected_index = int(self.predicted_class_index)
        self.contrast_index = contrast_index

        # 6. 调用 Captum 的 LIG 进行计算
        reference_tokens = [token.replace("Ġ", "") for token in self.decode(self.input_ids)]
        lig = LIGAttributions(
            custom_forward=self._forward,
            embeddings=embeddings,
            tokens=reference_tokens,
            input_ids=self.input_ids,
            ref_input_ids=self.ref_input_ids,
            sep_id=self.sep_idx,
            attention_mask=self.attention_mask,
            position_ids=self.position_ids,
            ref_position_ids=self.ref_position_ids,
            token_type_ids=self.token_type_ids,
            ref_token_type_ids=self.ref_token_type_ids,
            internal_batch_size=self.internal_batch_size,
            n_steps=self.n_steps,
        )

        if self._single_node_output:
            lig.summarize(flip_sign=flip_sign)
        else:
            lig.summarize()
        self.attributions = lig

    def _run(
            self,
            text_prev: str,
            text_curr: str,
            text_next: str,
            index: int = None,
            class_name: str = None,
            contrast_index: int = None,
            embedding_type: int = None,
            flip_sign: bool = False,
    ) -> list:  # type: ignore
        """运行三段式解释流程并返回归因。"""
        if embedding_type is None:
            embeddings = self.word_embeddings
        else:
            if embedding_type == 0:
                embeddings = self.word_embeddings
            elif embedding_type == 1:
                if self.accepts_position_ids and self.position_embeddings is not None:
                    embeddings = self.position_embeddings
                else:
                    warnings.warn(
                        "This model doesn't support position embeddings for attributions. Defaulting to word embeddings"
                    )
                    embeddings = self.word_embeddings
            else:
                embeddings = self.word_embeddings

        self.text_prev = text_prev
        self.text_curr = text_curr
        self.text_next = text_next

        self._calculate_attributions(
            embeddings=embeddings,
            index=index,
            class_name=class_name,
            contrast_index=contrast_index,
            flip_sign=flip_sign,
        )
        return self.word_attributions

    def __call__(
            self,
            text_prev: str = None,
            text_curr: str = None,
            text_next: str = None,
            text: str = None,
            index: int = None,
            class_name: str = None,
            contrast_index: int = None,
            embedding_type: int = 0,
            internal_batch_size: int = None,
            n_steps: int = None,
            flip_sign: bool = False,
            delimiter: str = "[SEP]",
    ):
        """对三段式文本执行解释并返回归因。"""
        if text is not None and (text_prev is None or text_curr is None or text_next is None):
            parts = text.split(delimiter)
            if len(parts) >= 3:
                text_prev = parts[0].strip()
                text_curr = parts[1].strip()
                text_next = parts[2].strip()
            else:
                text_prev = parts[0].strip() if len(parts) > 0 else ""
                text_curr = parts[1].strip() if len(parts) > 1 else ""
                text_next = parts[2].strip() if len(parts) > 2 else ""

        if n_steps:
            self.n_steps = n_steps
        if internal_batch_size:
            self.internal_batch_size = internal_batch_size
        return self._run(
            text_prev=text_prev,
            text_curr=text_curr,
            text_next=text_next,
            embedding_type=embedding_type,
            index=index,
            class_name=class_name,
            contrast_index=contrast_index,
            flip_sign=flip_sign,
        )
