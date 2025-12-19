from rlfp.data.filter import filter_rows


class DummyTokenizer:
    def encode(self, text, add_special_tokens=False):
        return text.split()


def test_filter_rows_length_and_dedup():
    rows = [
        {"instruction": "short prompt", "response": "good answer"},
        {"instruction": "short prompt", "response": "good answer"},  # duplicate
        {"instruction": "", "response": "missing prompt"},
    ]
    filtered, stats = filter_rows(
        rows,
        tokenizer_name="dummy",
        min_prompt_tokens=1,
        max_prompt_tokens=5,
        min_response_tokens=1,
        max_response_tokens=5,
        dedup=True,
        tokenizer=DummyTokenizer(),
    )
    assert stats["kept"] == 1
    assert stats["deduped"] == 1
    assert len(filtered) == 1
