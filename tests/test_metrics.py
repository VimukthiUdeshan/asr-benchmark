import math

from asr.metrics import wer_stats


def test_perfect():
    assert wer_stats(["the cat sat"], ["the cat sat"])["wer"] == 0


def test_insertion():
    s = wer_stats(["the cat sat"], ["the cat sat down"])
    assert s["ins"] == 1 and math.isclose(s["wer"], 1 / 3)


def test_substitution_and_deletion():
    s = wer_stats(["the cat sat on the mat"], ["the dog sat on mat"])
    assert (s["sub"], s["dele"], s["ins"]) == (1, 1, 0)
    assert math.isclose(s["wer"], 2 / 6)


def test_empty_hypothesis_is_all_deletions():
    s = wer_stats(["hello world"], [""])
    assert s["dele"] == 2 and s["wer"] == 1.0


def test_wer_can_exceed_one():
    assert wer_stats(["hi"], ["hi there how are you"])["wer"] == 4.0


def test_corpus_wer_is_not_mean_of_utterance_wers():
    # 1 error in 1 word, and 1 error in 99 words: corpus WER = 2/100, mean of WERs = ~0.505
    refs = ["a", " ".join(["w"] * 99)]
    hyps = ["b", " ".join(["w"] * 98 + ["x"])]
    assert math.isclose(wer_stats(refs, hyps)["wer"], 0.02)
