"""ROUGE-N, ROUGE-L and BLEU, written out with the details that change the numbers.

ROUGE-N compares n-gram overlap, clipped by how often each n-gram occurs in the reference, so a
hypothesis cannot score above 1 by repeating a word. ROUGE-L uses the longest common subsequence.
BLEU is corpus-level: it takes the geometric mean of clipped n-gram precisions up to 4 and multiplies
by a brevity penalty. Add-one smoothing is applied to orders with no matches, which is stated here
because it changes short-sentence scores a lot.
"""
from __future__ import annotations

import math
from collections import Counter


def _tokens(text) -> list[str]:
    if isinstance(text, str):
        return text.lower().split()
    return [str(token).lower() for token in text]


def _ngrams(tokens: list[str], n: int) -> Counter:
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


def rouge_n(hypothesis, reference, n: int = 1):
    """Return (recall, precision, f1) for n-gram overlap."""
    if n < 1:
        raise ValueError("n must be at least 1")
    candidate = _tokens(hypothesis)
    target = _tokens(reference)
    if not candidate or not target:
        raise ValueError("both texts must contain at least one token")
    candidate_grams = _ngrams(candidate, n)
    target_grams = _ngrams(target, n)
    overlap = sum(min(count, target_grams[gram]) for gram, count in candidate_grams.items())
    precision = overlap / max(sum(candidate_grams.values()), 1)
    recall = overlap / max(sum(target_grams.values()), 1)
    f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
    return recall, precision, f1


def _lcs_length(a: list[str], b: list[str]) -> int:
    if not a or not b:
        return 0
    previous = [0] * (len(b) + 1)
    for token in a:
        current = [0]
        for index, other in enumerate(b, start=1):
            if token == other:
                current.append(previous[index - 1] + 1)
            else:
                current.append(max(previous[index], current[-1]))
        previous = current
    return previous[-1]


def rouge_l(hypothesis, reference):
    """Return (recall, precision, f1) from the longest common subsequence."""
    candidate = _tokens(hypothesis)
    target = _tokens(reference)
    if not candidate or not target:
        raise ValueError("both texts must contain at least one token")
    lcs = _lcs_length(candidate, target)
    precision = lcs / len(candidate)
    recall = lcs / len(target)
    f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
    return recall, precision, f1


def bleu(hypotheses, references, max_n: int = 4, smooth: bool = True) -> float:
    """Corpus BLEU over parallel lists of hypotheses and references."""
    if isinstance(hypotheses, str) or isinstance(references, str):
        raise TypeError("pass lists of sentences, not a single string")
    hypotheses = list(hypotheses)
    references = list(references)
    if len(hypotheses) != len(references):
        raise ValueError("hypotheses and references must have the same length")
    if not hypotheses:
        raise ValueError("need at least one sentence pair")
    if max_n < 1:
        raise ValueError("max_n must be at least 1")

    matches = [0] * max_n
    totals = [0] * max_n
    candidate_length = reference_length = 0
    for hypothesis, reference in zip(hypotheses, references):
        candidate = _tokens(hypothesis)
        target = _tokens(reference)
        candidate_length += len(candidate)
        reference_length += len(target)
        for order in range(1, max_n + 1):
            candidate_grams = _ngrams(candidate, order)
            target_grams = _ngrams(target, order)
            matches[order - 1] += sum(min(count, target_grams[gram])
                                      for gram, count in candidate_grams.items())
            totals[order - 1] += max(sum(candidate_grams.values()), 0)

    precisions = []
    for order in range(max_n):
        if totals[order] == 0:
            continue
        if matches[order] == 0:
            if not smooth:
                return 0.0
            precisions.append(1.0 / (totals[order] + 1))       # add-one smoothing
        else:
            precisions.append(matches[order] / totals[order])
    if not precisions:
        raise ValueError("no n-grams to score")
    geometric = math.exp(sum(math.log(value) for value in precisions) / max_n)
    if candidate_length == 0:
        return 0.0
    brevity = 1.0 if candidate_length > reference_length else math.exp(
        1 - reference_length / candidate_length)
    return geometric * brevity
