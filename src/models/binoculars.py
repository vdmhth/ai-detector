"""M1: Binoculars, zero-shot. Score = -Binoculars, so that higher means AI as for the other models."""

from .logprob import Store


class M1:
    def __init__(self, store_dir, pair="falcon3_1b"):
        self.name = f"m1_binoculars_{pair}"
        self.store = Store(store_dir)

    def fit(self, train_rows):
        return self

    def score(self, texts):
        return -self.store.get(list(texts))[1]
