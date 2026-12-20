import pytest

from textmetrics import bleu, rouge_l, rouge_n

REFERENCE = "the cat sat on the mat"


def test_identical_text_scores_one():
    for value in rouge_n(REFERENCE, REFERENCE, 1):
        assert value == pytest.approx(1.0)
    assert rouge_l(REFERENCE, REFERENCE)[2] == pytest.approx(1.0)


def test_rouge_1_hand_computed():
    recall, precision, f1 = rouge_n("the cat sat", REFERENCE, 1)
    assert recall == pytest.approx(3 / 6)
    assert precision == pytest.approx(1.0)
    assert f1 == pytest.approx(2 * (3 / 6) * 1.0 / (3 / 6 + 1.0))


def test_rouge_2_hand_computed():
    recall, precision, _ = rouge_n("the cat sat", REFERENCE, 2)
    assert precision == pytest.approx(1.0)          # "the cat" and "cat sat"
    assert recall == pytest.approx(2 / 5)


def test_repetition_cannot_inflate_precision():
    recall, precision, _ = rouge_n("the the the the", REFERENCE, 1)
    assert precision == pytest.approx(0.5)          # clipped at the reference count of two


def test_rouge_l_uses_subsequence_not_contiguous():
    recall, precision, _ = rouge_l("cat on mat", REFERENCE)
    assert recall == pytest.approx(3 / 6)
    assert precision == pytest.approx(1.0)


def test_bleu_identical_is_one():
    assert bleu([REFERENCE], [REFERENCE]) == pytest.approx(1.0)


def test_bleu_penalises_short_hypotheses():
    short = bleu(["the cat"], [REFERENCE])
    longer = bleu([REFERENCE], [REFERENCE])
    assert short < longer


def test_bleu_zero_match_without_smoothing():
    assert bleu(["dogs bark loudly outside"], [REFERENCE], smooth=False) == 0.0
    assert bleu(["dogs bark loudly outside"], [REFERENCE], smooth=True) > 0.0


def test_bleu_validation():
    with pytest.raises(TypeError):
        bleu(REFERENCE, REFERENCE)
    with pytest.raises(ValueError):
        bleu(["a"], ["a", "b"])
    with pytest.raises(ValueError):
        bleu([], [])
    with pytest.raises(ValueError):
        bleu(["a b c"], ["a b c"], max_n=0)
    with pytest.raises(ValueError):
        rouge_n("", REFERENCE)
    with pytest.raises(ValueError):
        rouge_l(REFERENCE, "")
