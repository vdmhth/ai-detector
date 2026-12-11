import json

import pytest

from src.io import digest, read_jsonl
from src.preprocessing.clean import clean_text, drop_reasons, final_records
from src.preprocessing.cli import main
from src.preprocessing.normalize import normalize

BODY = "Phones help students stay safe and reach their parents. " * 3


def test_normalize_repairs_encoding_punctuation_and_paragraphs():
    raw = "youÃ\x82Â¨re shoudnÂ´t\xa0 at fault\x97the driver \x93quote\x94 “yes”…​\r\nnext\n\n\n line"
    assert normalize(raw) == "you're shoudn't at fault - the driver \"quote\" \"yes\"...\n\nnext\n\nline"


def test_normalize_maps_gpt_oss_hyphens_and_spaces():
    assert normalize("a well‑rounded, life‐long plan at 9 a.m.") == "a well-rounded, life-long plan at 9 a.m."


def test_letter_frame_is_stripped_in_any_class():
    letter = f"Dear Principal, {BODY}\n\nThank you for considering this.\n\nSincerely,\nA Concerned Student"
    text, flags = clean_text(letter)
    assert text == BODY.strip() and flags["greeting"] == flags["signoff"] == 1
    human = f"Feb.15,2011\n\nDear TEACHER_NAME,\n\n{BODY}\n\nSincerley,\n\nSTUDENT_NAME   "
    text, flags = clean_text(human)
    assert text == BODY.strip() and flags["letter_header"] == 1
    for ending in ("eighth grader,\n\nSTUDENT_NAME", "Sincerely:STUDENT_NAME", "-STUDENT_NAME", "From:\n\nPROPER_NAME"):
        assert clean_text(f"{BODY}\n\n{BODY}\n\n{ending}")[0] == f"{BODY.strip()}\n\n{BODY.strip()}"
    assert clean_text(f"{BODY} Sincerely, STUDENT_NAME")[0] == BODY.strip()


def test_ordinary_sentences_survive():
    for text in (f"{BODY} From then on, it was fine.", f"Dear principal I think phones are good. {BODY}",
                 f"{BODY}\n\nI hope this helps with your decision."):
        assert clean_text(text)[0] == normalize(text)


def test_title_markdown_and_assistant_chatter():
    text, flags = clean_text(f"Sure! Here is your essay:\n\n# Phones & Driving\n\n**Phones** are risky. {BODY}\n\n"
                             "Let me know if you want changes!")
    assert text == f"Phones are risky. {BODY.strip()}"
    assert flags["opener"] == flags["closer"] == flags["title"] == 1 and flags["markdown"] == 2
    # After a greeting a short line is a broken sentence, not a title.
    assert clean_text(f"Dear Principal,\n\nI am writing because\n\n{BODY}")[0].startswith("I am writing because")


@pytest.mark.parametrize("raw", [f"<think>plan</think>{BODY}", f"plan</think>\n\n{BODY}",
                                 f"analysisWe need an essay.assistantfinal{BODY}",
                                 f"<|channel|>analysis<|message|>x<|end|><|start|>assistant<|channel|>final<|message|>{BODY}"])
def test_reasoning_is_removed(raw):
    assert clean_text(raw)[0] == BODY.strip()


def test_placeholders_become_one_token():
    text, flags = clean_text(f"Ask Generic_Name, genric_name, SCHOOL_NAMEto and [Your Name] at Generic_School. {BODY}")
    assert text.startswith("Ask [NAME], [NAME], [NAME] and [NAME] at [NAME].") and flags["placeholder"] == 5
    assert clean_text(text)[0] == text  # idempotent


def test_drop_reasons():
    record = {"status": "success", "n_words_target": 600}
    long_text = "word " * 200 + "end."
    assert drop_reasons(long_text) == [] and drop_reasons(long_text, record) == ["below_target"]
    assert drop_reasons("I'm sorry, but I can't write that." + " word" * 130,
                        {"status": "truncated", "n_words_target": 150}) == \
        ["status_truncated", "refusal", "no_final_punctuation"]
    assert drop_reasons("short.") == ["too_short"]
    assert drop_reasons("слово " * 130) == ["non_english", "non_latin"]
    # One word of salad is enough; accented Latin is not.
    assert drop_reasons(long_text + " alien工程 Moшен") == ["non_latin"]
    assert drop_reasons(long_text + " Bogotá, naïve, Pokémon.") == []


def test_italics_greetings_and_slot_signoffs():
    text, flags = clean_text(f"It *really* matters and *who's to blame* is clear. *_* {BODY}")
    assert text == f"It really matters and who's to blame is clear. *_* {BODY.strip()}" and flags["markdown"] == 1
    for greeting in ("To the Honorable Senator [Name],\n\n", "To the principal:\n\n", "To the Honorable Senator, "):
        assert clean_text(f"{greeting}{BODY}")[0] == BODY.strip()
    ending = "Sincerely,\n\n[Your Name]\n\n[Your Address]\n\n[City, State]\n\n[Email Address]"
    assert clean_text(f"{BODY}\n\n{ending}")[0] == BODY.strip()
    # A short last sentence before a placeholder signature is not a name line.
    assert clean_text(f"{BODY}\n\nI agree with Policy # 1.\n\n-STUDENT_NAME")[0] == f"{BODY.strip()}\n\nI agree with Policy # 1."


def test_gpt_oss_text_before_the_last_final_marker_is_removed():
    raw = f"analysisPlan.assistantfinalTake a position on this issue.assistantfinal{BODY}"
    assert clean_text(raw)[0] == BODY.strip()


def raw_record(job_id, status, **extra):
    return {"job_id": job_id, "status": status, "model_key": "qwen_9b", "model_config_fingerprint": "a",
            "raw_text": f"Dear Senator,\n\n{BODY}\n\nSincerely,\nA Concerned Student", "n_words": 40,
            "n_words_target": 150, "sampled_parameters": {"temperature": 0.7, "top_p": 0.95}, **extra}


def test_final_records_prefers_success_and_skips_pilot():
    rows = [raw_record("ai-1", "error"), raw_record("ai-1", "success"), raw_record("ai-1", "truncated"),
            raw_record("ai-2", "error"), raw_record("ai-2", "truncated"), raw_record("ai-3", "success", pilot=True)]
    assert [(r["job_id"], r["status"]) for r in final_records(rows)] == [("ai-1", "success"), ("ai-2", "truncated")]
    with pytest.raises(ValueError, match="different model configs"):
        final_records([raw_record("ai-1", "success"), raw_record("ai-2", "success", model_config_fingerprint="b")])


def test_cli_writes_human_and_ai(tmp_path, capsys):
    essays = [{"id": "H1", "text": f"Dear TEACHER_NAME,\n\n{BODY * 5}\n\nSincerely,\n\nSTUDENT_NAME", "prompt": "p",
               "task": "independent", "grade": 8, "n_words": 100}]
    context = {"schema_version": 1, "essays": essays}
    context["fingerprint"] = digest(context)
    (tmp_path / "context.json").write_text(json.dumps(context), encoding="utf-8")
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / "qwen_9b.jsonl").write_text(json.dumps(raw_record("ai-1", "success")) + "\n", encoding="utf-8")
    argv = ["clean", "--context", str(tmp_path / "context.json"), "--raw", str(tmp_path / "raw"),
            "--output-dir", str(tmp_path / "clean")]
    assert main(argv) == 0
    human, ai = read_jsonl(tmp_path / "clean" / "human.jsonl"), read_jsonl(tmp_path / "clean" / "ai.jsonl")
    assert human[0]["text"] == (BODY * 5).strip() and human[0]["drop_reasons"] == []
    assert ai[0]["text"] == BODY.strip() and ai[0]["drop_reasons"] == ["too_short", "below_target"] and ai[0]["temperature"] == 0.7
    assert json.loads(capsys.readouterr().out)["qwen_9b"]["kept"] == 0
    assert main(argv) == 0  # identical rerun is harmless
