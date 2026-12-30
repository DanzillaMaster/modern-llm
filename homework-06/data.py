import random
import re

SEED = 42
SIZES = {"train": 32, "test": 200}
INSTRUCTION = "Please reason step by step, and put your final answer within \\boxed{}."


def sample_indices(total: int, n: int, seed: int = SEED) -> list[int]:
    return random.Random(seed).sample(range(total), n)


def load_split(split: str) -> list[dict]:
    from datasets import load_dataset

    dataset = load_dataset("openai/gsm8k", "main", split=split)
    return [
        {"index": i, "question": dataset[i]["question"], "answer": gold_answer(dataset[i]["answer"])}
        for i in sample_indices(len(dataset), SIZES[split])
    ]


def build_prompt(tokenizer, question: str) -> list[int]:
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": f"{question}\n{INSTRUCTION}"}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def gold_answer(solution: str) -> str:
    return normalize(solution.split("####")[-1])


def normalize(number: str) -> str:
    number = number.strip().replace(",", "").replace("$", "").rstrip(".")
    try:
        value = float(number)
    except ValueError:
        return number
    return str(int(value)) if value == int(value) else str(value)


def predicted_answer(text: str) -> str | None:
    boxed = re.findall(r"\\boxed\{([^{}]*)\}", text)
    if boxed:
        return normalize(boxed[-1])
    numbers = re.findall(r"-?\d[\d,]*\.?\d*", text)
    return normalize(numbers[-1]) if numbers else None
