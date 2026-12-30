from asr.normalize import get_normalizer


def test_case_and_punctuation_ignored():
    n = get_normalizer("english")
    assert n("HELLO WORLD") == n("Hello, world!")


def test_spoken_number_equals_digits():
    n = get_normalizer("english")
    assert n("Twenty dollars.") == n("20 dollars")


def test_simple_keeps_apostrophe_words_whole():
    assert get_normalizer("simple")("It's FINE, ok?") == "it's fine ok"
