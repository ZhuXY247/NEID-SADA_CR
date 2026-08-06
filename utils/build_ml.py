import numpy as np

from utils.tools import set_seed


def seed_everything(seed_value: int) -> None:
    """统一设置各类随机种子（委托给 utils.tools.set_seed）。"""
    set_seed(seed_value)


def validate_attribution_token_alignment(
    original_input_ids,
    attribution_input_ids,
    attention_mask=None,
):
    """Fail fast when decode/re-tokenize changed token positions used by IG.

    Teacher attributions are indexed in the explainer's reconstructed input.
    Those indices are only safe as supervision for the dataloader input when
    the two active token-id sequences are exactly identical.
    """
    if hasattr(original_input_ids, "detach"):
        original_input_ids = original_input_ids.detach().cpu().reshape(-1).tolist()
    else:
        original_input_ids = list(original_input_ids)
    if hasattr(attribution_input_ids, "detach"):
        attribution_input_ids = (
            attribution_input_ids.detach().cpu().reshape(-1).tolist()
        )
    else:
        attribution_input_ids = list(attribution_input_ids)

    if attention_mask is not None:
        if hasattr(attention_mask, "detach"):
            attention_mask = attention_mask.detach().cpu().reshape(-1).tolist()
        else:
            attention_mask = list(attention_mask)
        original_input_ids = [
            token_id
            for token_id, is_active in zip(original_input_ids, attention_mask)
            if int(is_active) > 0
        ]

    if original_input_ids != attribution_input_ids:
        mismatch = next(
            (
                index
                for index, (original, reconstructed) in enumerate(
                    zip(original_input_ids, attribution_input_ids)
                )
                if original != reconstructed
            ),
            min(len(original_input_ids), len(attribution_input_ids)),
        )
        raise ValueError(
            "Teacher attribution token alignment failed after decode/re-tokenize: "
            f"first_mismatch={mismatch}, original_length={len(original_input_ids)}, "
            f"reconstructed_length={len(attribution_input_ids)}."
        )


def get_whole_word_attributions(
    word_attributions,
    special_token_positions=None,
):
    """将子词级归因合并为整词级归因。

    额外处理方括号说话者标记（[s]/[t]/[S]/[T]）：
    BERT tokenizer 将其切为三个独立 token（'['、's'/'t'、']'）。
    合并时仅取中间字母位的归因值作为该标记的归因，与
    build_whole_word_token_spans 的处理逻辑保持一致。
    """
    # In CONTEXT mode there are internal [SEP] tokens in addition to the
    # leading [CLS] and trailing [SEP].  Filter every special position before
    # word merging and, critically, before the teacher's top-k budget is
    # computed.  The legacy path retains the old first/last trimming behavior
    # for callers that do not provide an explicit mask.
    explicit_special_positions = special_token_positions is not None
    special_token_positions = {
        int(position) for position in (special_token_positions or [])
    }

    sentence = []
    whole_word_attributions = []
    word_idxs = []
    i = -1
    while True:
        whole_word_attribution = []
        word_idx = []
        i = i + 1
        if i >= len(word_attributions):
            break

        if i in special_token_positions:
            continue

        token = word_attributions[i][0]

        # 检测说话者方括号标记：[ + s/t + ] → 合并为一个 word，仅取中间字母的归因
        if (
            token == '['
            and i + 2 < len(word_attributions)
            and i + 1 not in special_token_positions
            and i + 2 not in special_token_positions
        ):
            middle_token = word_attributions[i + 1][0]
            end_token = word_attributions[i + 2][0]
            if end_token == ']' and middle_token.lower() in {'s', 't'}:
                whole_word = '[' + middle_token + ']'
                # 仅使用中间字母的归因值（与 build_whole_word_token_spans 一致）
                middle_att = word_attributions[i + 1][1].astype(float)
                sentence.append(whole_word)
                whole_word_attributions.append(np.mean(middle_att))
                word_idxs.append([i + 1])  # 仅记录中间字母位的 index
                i += 2
                continue

        whole_word = token
        whole_word_attribution.append(word_attributions[i][1].astype(float))
        word_idx.append(i)

        while (
            i + 1 < len(word_attributions)
            and i + 1 not in special_token_positions
            and word_attributions[i + 1][0].startswith('##')
        ):
            i = i + 1
            whole_word = whole_word + word_attributions[i][0][2:]
            whole_word_attribution.append(word_attributions[i][1].astype(float))
            word_idx.append(i)

        sentence.append(whole_word)

        whole_word_attributions.append(np.mean(whole_word_attribution))
        word_idxs.append(word_idx)

    if word_idxs:
        assert word_idxs[-1][-1] < len(word_attributions), print('word_attributions error')
    
    result = []
    if explicit_special_positions:
        core_sentence = sentence
        core_attributions = whole_word_attributions
        core_word_idxs = word_idxs
    else:
        core_sentence = sentence[1:-1]
        core_attributions = whole_word_attributions[1:-1]
        core_word_idxs = word_idxs[1:-1]

    for whole_word, att, word_idx in zip(
        core_sentence, core_attributions, core_word_idxs
    ):
        result.append([whole_word, att, word_idx])
    result = np.array(result, dtype=object)

    return result


def build_speaker_marker_token_mask(input_ids, special_tokens_mask, tokenizer):
    """Return token positions occupied by textual ``[S]``/``[T]`` markers.

    Speaker markers are model inputs when ``WITH_SPEAKER=1`` but they are not
    augmentation candidates: corrupting them would make the textual role and
    the fixed ``speaker_ids`` condition disagree.  Keep this mask separate
    from ``special_tokens_mask`` because the context pooler may still consume
    the marker tokens as ordinary text.
    """
    if hasattr(input_ids, "tolist"):
        input_ids = input_ids.tolist()
    if hasattr(special_tokens_mask, "tolist"):
        special_tokens_mask = special_tokens_mask.tolist()
    tokens = tokenizer.convert_ids_to_tokens(input_ids)
    protected = [False] * len(tokens)
    for pos in range(max(0, len(tokens) - 2)):
        if (
            tokens[pos] == "["
            and tokens[pos + 1].lower() in {"s", "t"}
            and tokens[pos + 2] == "]"
            and not any(
                bool(special_tokens_mask[index])
                for index in (pos, pos + 1, pos + 2)
            )
        ):
            protected[pos : pos + 3] = [True, True, True]
    return protected


def build_whole_word_token_spans(
    input_ids,
    special_tokens_mask,
    tokenizer,
    exclude_speaker_markers=False,
):
    """根据 WordPiece 切分结果构造整词 token span。

    额外处理方括号角色标记（如 [t]、[s]、[T]、[S]）：
    BERT tokenizer 将其切成三个独立 token（'['、't'/'s'、']'）。
    对这类标记仅保留中间字母位作为 span，避免把 '[' 与 ']'
    纳入词级噪声概率计算。
    """
    if hasattr(input_ids, "tolist"):
        input_ids = input_ids.tolist()
    if hasattr(special_tokens_mask, "tolist"):
        special_tokens_mask = special_tokens_mask.tolist()

    tokens = tokenizer.convert_ids_to_tokens(input_ids)
    spans = []
    current_span = []
    in_bracket = False  # 是否正在积累方括号标记内的 token
    skip_until = -1

    for pos, (token, is_special) in enumerate(zip(tokens, special_tokens_mask)):
        if pos <= skip_until:
            continue

        if is_special:
            if current_span:
                spans.append(current_span)
                current_span = []
            in_bracket = False
            continue

        # 方括号说话者标记：[ + s/t + ] 仅保留中间字母位
        if token == '[' and not in_bracket:
            next_pos = pos + 1
            end_pos = pos + 2
            if end_pos < len(tokens):
                middle_token = tokens[next_pos]
                end_token = tokens[end_pos]
                if end_token == ']' and middle_token.lower() in {'s', 't'} and not special_tokens_mask[next_pos]:
                    if current_span:
                        spans.append(current_span)
                    if not exclude_speaker_markers:
                        spans.append([next_pos])
                    skip_until = end_pos
                    in_bracket = False
                    current_span = []
                    continue

            # 开始积累一个方括号标记
            if current_span:
                spans.append(current_span)
            current_span = [pos]
            in_bracket = True
            continue

        if in_bracket:
            # 继续把内容（'t'/'s'/...）和右括号（']'）合并进当前 span
            current_span.append(pos)
            if token == ']':
                # 方括号标记结束，提交这个整体 span
                spans.append(current_span)
                current_span = []
                in_bracket = False
            continue

        # 普通 WordPiece 续词（'##xxx'）
        if token.startswith('##') and current_span:
            current_span.append(pos)
        else:
            if current_span:
                spans.append(current_span)
            current_span = [pos]

    if current_span:
        spans.append(current_span)
    return spans


def build_batch_whole_word_token_spans(
    input_ids_batch,
    special_tokens_mask_batch,
    tokenizer,
    exclude_speaker_markers=False,
):
    """为 batch 构造整词 token span。"""
    batch_spans = []
    for input_ids, special_tokens_mask in zip(input_ids_batch, special_tokens_mask_batch):
        batch_spans.append(
            build_whole_word_token_spans(
                input_ids,
                special_tokens_mask,
                tokenizer,
                exclude_speaker_markers=exclude_speaker_markers,
            )
        )
    return batch_spans


def aggregate_token_attributions_by_spans(token_attributions, word_spans):
    """Aggregate token IG into word importance as ``mean(abs(token IG))``.

    Taking the absolute value before averaging prevents opposite-signed
    WordPiece attributions from cancelling and making an important word look
    safe to perturb.
    """
    token_values = np.asarray(token_attributions, dtype=np.float64).reshape(-1)
    word_importances = []
    for span in word_spans:
        positions = np.asarray(span, dtype=np.int64)
        if positions.size == 0:
            continue
        if positions.min() < 0 or positions.max() >= token_values.size:
            raise ValueError("Word span falls outside the token attribution table.")
        word_importances.append(float(np.abs(token_values[positions]).mean()))
    return np.asarray(word_importances, dtype=np.float32)
