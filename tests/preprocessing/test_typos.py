import pandas as pd

from src.preprocessing.typos import WORD, inject_typos, seed_of, with_typos

TEXT = "I think students should walk to school because walking keeps them healthy and awake. " * 40


def test_rate_reproducibility_and_untouched_tokens():
    noisy = inject_typos(TEXT, 0.05, seed=1)
    assert noisy == inject_typos(TEXT, 0.05, seed=1) != inject_typos(TEXT, 0.05, seed=2)
    words, changed = TEXT.split(), sum(a != b for a, b in zip(TEXT.split(), noisy.split()))
    eligible = len(WORD.findall(TEXT))
    assert 0.02 * eligible < changed < 0.09 * eligible
    assert len(noisy.split()) == len(words)  # typos change letters, never the word count
    assert inject_typos(TEXT, 0.0) == TEXT
    assert inject_typos("Ask [NAME] to go.", 1.0, seed=3).count("[NAME]") == 1
    assert inject_typos("I go to it", 1.0) == "i go to it"  # 2-letter words are never changed


def test_with_typos_is_seeded_by_id():
    rows = pd.DataFrame({"id": ["a", "b"], "text": [TEXT, TEXT]})
    noisy = with_typos(rows, 0.05)
    assert noisy["text"][0] == inject_typos(TEXT, 0.05, seed_of("a")) != noisy["text"][1]
    assert rows["text"][0] == TEXT  # the input frame is not modified
