"""Score three candidate summaries against one reference."""
from textmetrics import bleu, rouge_l, rouge_n

reference = "the quick brown fox jumps over the lazy dog"
candidates = {
    "identical": "the quick brown fox jumps over the lazy dog",
    "padded": "the quick brown fox jumps over the lazy dog and then runs away into the forest",
    "short": "a fox jumps over a dog",
}

print(f"reference: {reference}")
print()
print(f"{'candidate':10} {'ROUGE-1 F':>10} {'ROUGE-2 F':>10} {'ROUGE-L F':>10} {'BLEU':>7}")
for name, text in candidates.items():
    r1 = rouge_n(text, reference, 1)
    r2 = rouge_n(text, reference, 2)
    rl = rouge_l(text, reference)
    score = bleu([text], [reference])
    print(f"{name:10} {r1[2]:10.3f} {r2[2]:10.3f} {rl[2]:10.3f} {score:7.3f}")

print()
print("the same scores split into recall and precision, which is where the padded one shows itself:")
for name, text in candidates.items():
    recall, precision, _ = rouge_n(text, reference, 1)
    print(f"  {name:10} recall {recall:5.3f}  precision {precision:5.3f}")

print()
print("BLEU over a two-sentence corpus:")
corpus_reference = ["the cat sat on the mat", "the dog barked at the postman"]
for name, hypothesis in (("close", ["the cat sat on the mat", "the dog barked at the postman"]),
                         ("one word off", ["the cat sat on a mat", "the dog barked at the postman"]),
                         ("short", ["the cat sat", "the dog barked"])):
    print(f"  {name:12} {bleu(hypothesis, corpus_reference):.3f}")
