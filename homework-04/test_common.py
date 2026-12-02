import pytest
from datasets import load_dataset_builder

from common import LABELS, SYSTEM_PROMPT, build_messages, parse_prediction


def test_labels_follow_dataset_id_order():
    names = load_dataset_builder("dair-ai/emotion").info.features["label"].names
    assert LABELS == names


def test_build_messages_without_label_has_no_assistant_turn():
    m = build_messages("i feel great")
    assert [x["role"] for x in m] == ["system", "user"]
    assert m[1]["content"] == "i feel great"


def test_build_messages_with_label_ends_with_label_word():
    assert build_messages("x", 3)[-1] == {"role": "assistant", "content": "anger"}


def test_system_prompt_names_every_label():
    assert all(label in SYSTEM_PROMPT for label in LABELS)


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("joy", 1),
        (" Joy\n", 1),
        ("joy.", 1),
        ("sadness and more", 0),
        ("happy", None),
        ("", None),
    ],
)
def test_parse_prediction(raw, expected):
    assert parse_prediction(raw) == expected
