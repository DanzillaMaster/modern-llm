import pytest

from data import build_prompt, gold_answer, predicted_answer, sample_indices


def test_sampling_is_fixed_by_seed():
    assert sample_indices(1319, 200) == sample_indices(1319, 200)
    assert len(set(sample_indices(1319, 200))) == 200
    assert sample_indices(1319, 200) != sample_indices(1319, 200, seed=0)


def test_answers():
    assert gold_answer("so 3 + 4 = 7\n#### 1,234") == "1234"
    assert predicted_answer("... so \\boxed{18} dollars") == "18"
    assert predicted_answer("The total is $1,200.") == "1200"
    assert predicted_answer("\\boxed{2.50}") == "2.5"
    assert predicted_answer("no digits") is None


def test_prompt_has_thinking_disabled():
    transformers = pytest.importorskip("transformers")
    try:
        tokenizer = transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    except OSError:
        pytest.skip("tokenizer not reachable")
    text = tokenizer.decode(build_prompt(tokenizer, "What is 2+2?"))
    assert text.startswith("<|im_start|>user\nWhat is 2+2?")
    assert text.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
