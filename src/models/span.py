"""Head + tail span read by every token model, so all branches see the same text. 128 + 382 tokens (Sun et al. 2019)
fill DeBERTa's 512 with [CLS] and [SEP]."""

HEAD, TAIL = 128, 382


def head_tail(text, tokenizer, head=HEAD, tail=TAIL):
    """Cut at the token boundaries of a fast tokenizer; short essays stay whole."""
    offsets = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    if len(offsets) <= head + tail:
        return text
    return text[:offsets[head - 1][1]] + " " + text[offsets[-tail][0]:].lstrip()
