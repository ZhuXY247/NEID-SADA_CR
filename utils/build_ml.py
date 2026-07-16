from functools import lru_cache

import nltk
import numpy as np

from utils.tools import set_seed


# 自动确保 NLTK POS tagger 资源存在，避免运行时 LookupError。
# averaged_perceptron_tagger_eng 是 NLTK 3.8+ 的新名称，旧版本用 averaged_perceptron_tagger。
@lru_cache(maxsize=1)
def _ensure_nltk_resources():
    for resource in ("averaged_perceptron_tagger", "averaged_perceptron_tagger_eng"):
        try:
            nltk.data.find(f"taggers/{resource}")
        except LookupError:
            try:
                nltk.download(resource, quiet=True)
            except Exception:
                pass  # 离线环境下跳过，真正使用 POS 标注时再报告资源缺失。


def seed_everything(seed_value: int) -> None:
    """统一设置各类随机种子（委托给 utils.tools.set_seed）。"""
    set_seed(seed_value)


def get_whole_word_attributions(word_attributions, with_pos=False):
    """将子词级归因合并为整词级归因。

    额外处理方括号说话者标记（[s]/[t]/[S]/[T]）：
    BERT tokenizer 将其切为三个独立 token（'['、's'/'t'、']'）。
    合并时仅取中间字母位的归因值作为该标记的归因，与
    build_whole_word_token_spans 的处理逻辑保持一致。
    """
    if with_pos:
        _ensure_nltk_resources()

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

        token = word_attributions[i][0]

        # 检测说话者方括号标记：[ + s/t + ] → 合并为一个 word，仅取中间字母的归因
        if token == '[' and i + 2 < len(word_attributions):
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

        while i + 1 < len(word_attributions) and word_attributions[i + 1][0].startswith('##'):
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
    core_sentence = sentence[1:-1]
    core_attributions = whole_word_attributions[1:-1]
    core_word_idxs = word_idxs[1:-1]

    if with_pos:
        # NLTK 在极短输入或异常分词返回下，可能给出空列表或结构不规整对象，
        # 不能假设可直接做 [:, 1] 二维切片。
        pos_pairs = nltk.pos_tag(core_sentence) if core_sentence else []
        allowed_pos = {
            'JJ', 'JJR', 'JJS',
            'NN', 'NNS', 'NNP', 'NNPS',
            'RB', 'RBR', 'RBS',
            'UH',
            'VB', 'VBD', 'VBG', 'VBN', 'VBP', 'VBZ',
            'WRB',
        }
        for whole_word, att, pos_pair, word_idx in zip(core_sentence, core_attributions, pos_pairs, core_word_idxs):
            pos = pos_pair[1] if isinstance(pos_pair, (list, tuple)) and len(pos_pair) > 1 else None
            if pos in allowed_pos:
                result.append([whole_word, att, word_idx])
    else:
        for whole_word, att, word_idx in zip(core_sentence, core_attributions, core_word_idxs):  # 排除 [CLS] 与 [SEP]
            result.append([whole_word, att, word_idx])
    result = np.array(result, dtype=object)

    return result


def build_whole_word_token_spans(input_ids, special_tokens_mask, tokenizer):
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


def build_batch_whole_word_token_spans(input_ids_batch, special_tokens_mask_batch, tokenizer):
    """为 batch 构造整词 token span。"""
    batch_spans = []
    for input_ids, special_tokens_mask in zip(input_ids_batch, special_tokens_mask_batch):
        batch_spans.append(build_whole_word_token_spans(input_ids, special_tokens_mask, tokenizer))
    return batch_spans
