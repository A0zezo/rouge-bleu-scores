# rouge-bleu-scores

ROUGE-N, ROUGE-L and BLEU written out by hand, with the details that change the numbers: n-gram counts clipped by the reference, longest-common-subsequence for ROUGE-L, a brevity penalty and add-one smoothing for BLEU.

## Layout

```
textmetrics/scores.py    rouge_n, rouge_l, bleu
tests/test_scores.py     9 tests
demo.py                  the run below
```

## Run it

```
pip install -r requirements.txt
python demo.py
python -m pytest -q
```

## Real output

`python demo.py`:

```
reference: the quick brown fox jumps over the lazy dog

candidate   ROUGE-1 F  ROUGE-2 F  ROUGE-L F    BLEU
identical       1.000      1.000      1.000   1.000
padded          0.720      0.696      0.720   0.513
short           0.533      0.308      0.533   0.218

the same scores split into recall and precision, which is where the padded one shows itself:
  identical  recall 1.000  precision 1.000
  padded     recall 1.000  precision 0.562
  short      recall 0.444  precision 0.667

BLEU over a two-sentence corpus:
  close        1.000
  one word off 0.778
  short        0.368
```

`python -m pytest -q`:

```
.........                                                                [100%]
9 passed in 0.01s
```

## What the numbers say

- An identical candidate scores 1.000 on ROUGE-1, ROUGE-2, ROUGE-L and BLEU, as it should.
- A padded candidate (the reference plus extra words) scores ROUGE-1 F 0.720 with recall 1.000 and precision 0.562, and BLEU 0.513. The recall number alone would call it perfect.
- A short candidate scores ROUGE-1 F 0.533 with recall 0.444 and precision 0.667, and BLEU 0.218.
- On a two-sentence corpus, one changed word takes BLEU from 1.000 to 0.778, and dropping the last two words of each sentence takes it to 0.368.
- Repeating a word cannot inflate the score: `the the the the` against a reference with two `the` gives precision 0.5, clipped at the reference count.

## Limits

- ROUGE-N counts n-grams, so word order inside the n-gram only. ROUGE-2 at 0.696 does not mean the sentences read alike.
- ROUGE-L here is a single longest common subsequence. The usual `ROUGE-Lsum` variant, which sums over sentence pairs, is not implemented, so multi-sentence summaries will score differently from published tools.
- BLEU takes one reference per sentence. Multiple references, `mteval` smoothing and the standard tokenizer are all absent, so the numbers are not comparable to a BLEU reported by a benchmark.
- Add-one smoothing inflates short-sentence scores on purpose; `smooth=False` returns 0.0 instead.
- Tokenisation is lowercase whitespace splitting, so punctuation attaches to words and no language but English is handled sensibly.
