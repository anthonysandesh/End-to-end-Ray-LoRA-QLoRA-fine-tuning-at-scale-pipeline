from rlfp.tracking.token_count import count_eval_tokens, count_train_tokens


class DummyTokenizer:
    def encode(self, text, add_special_tokens=False):
        return text.split()


def test_count_train_tokens():
    examples = [
        {"instruction": "hello world", "input": "", "output": "fine tune"},
        {"instruction": "another", "input": "input", "output": "output text"},
    ]
    tok = DummyTokenizer()
    tokens = count_train_tokens(examples, tok)
    assert tokens == 8  # space-based dummy tokenizer


def test_count_eval_tokens():
    outputs = ["one two", "three"]
    tok = DummyTokenizer()
    assert count_eval_tokens(outputs, tok) == 2 + 1
