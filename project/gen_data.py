"""Random expressions within the benchmark limits, split by split_guard."""

from __future__ import annotations

import argparse
import itertools
import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path

import arith

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "benchmark"))
from split_guard import canonical_key, partition  # noqa: E402

SPEC = json.loads((ROOT / "benchmark" / "spec.json").read_text())
LIMIT = int(SPEC["max_abs_intermediate"])
MAX_DEPTH = SPEC["max_parenthesis_depth"]
GROUPS = ("add", "sub", "mul", "div", "mixed")
STRUCTURES = ("simple", "chain", "grouped", "nested")
SYMBOL = {"add": "+", "sub": "-", "mul": "*", "div": "/"}
MIXED_COMBOS = [set(c) for k in (2, 3, 4) for c in itertools.combinations("+-*/", k)]

# main shapes seen in the public set, then rarer variants for robustness
GROUPED = [("(NoN)o(NoN)", 6), ("(NoN)oN", 1), ("No(NoN)", 1), ("(NoNoN)oN", 1), ("(NoN)oNoN", 1)]
NESTED = [
    ("No(No(NoN))", 4),
    ("No(No((NoN)o(NoN)))", 4),
    ("((NoN)oN)oN", 1),
    ("No((NoN)oN)", 1),
    ("(No(NoN))oN", 1),
]


@dataclass
class Node:
    op: str | None = None
    left: "Node | None" = None
    right: "Node | None" = None
    paren: bool = False
    value: int = 0
    digits: int = 1

    def render(self) -> str:
        s = str(self.value) if self.op is None else self.left.render() + self.op + self.right.render()
        return f"({s})" if self.paren else s


def parse(template: str) -> Node:
    """Recursive descent over N, operators and parentheses."""
    pos = 0

    def factor() -> Node:
        nonlocal pos
        if template[pos] == "(":
            pos += 1
            node = expr()
            pos += 1
            node.paren = True
            return node
        pos += 1
        return Node()

    def chain(sub, ops) -> Node:
        nonlocal pos
        node = sub()
        while pos < len(template) and template[pos] in ops:
            op = template[pos]
            pos += 1
            node = Node(op=op, left=node, right=sub())
        return node

    def term() -> Node:
        return chain(factor, "*/")

    def expr() -> Node:
        return chain(term, "+-")

    return expr()


def leaves(node: Node) -> list[Node]:
    return [node] if node.op is None else leaves(node.left) + leaves(node.right)


def special(rng: random.Random, digits: int) -> int:
    kind = rng.randrange(4)
    if kind == 0:
        return rng.choice([0, 1])
    if kind == 1:
        return 10 ** (digits - 1)
    if kind == 2:
        return 10**digits - 1
    return int(str(rng.randrange(1, 10)) * digits)


def number(rng: random.Random, digits: int, mult: int) -> int:
    """Random multiple of `mult` with about `digits` digits."""
    if mult == 1:
        if rng.random() < 0.08:
            return special(rng, digits)
        return rng.randrange(10 ** (digits - 1) if digits > 1 else 0, 10**digits)
    lo = -(-(10 ** (digits - 1)) // mult)
    hi = (10**digits - 1) // mult
    if lo > hi:
        return mult * rng.randrange(1, 4)
    return mult * rng.randrange(max(lo, 1), hi + 1)


def assign(node: Node, rng: random.Random, mult: int = 1) -> int:
    """Fill leaves so every division is exact; value is divisible by `mult`."""
    if node.op is None:
        node.value = number(rng, node.digits, mult)
        return node.value
    if node.op == "/":
        for _ in range(8):
            r = assign(node.right, rng)
            if r:
                break
        else:
            raise arith.InexactDivision("zero divisor")
        left = assign(node.left, rng, mult * abs(r))
        return left // r
    if node.op == "*":
        if rng.random() < 0.5:
            return assign(node.left, rng, mult) * assign(node.right, rng)
        return assign(node.left, rng) * assign(node.right, rng, mult)
    left, right = assign(node.left, rng, mult), assign(node.right, rng, mult)
    return left + right if node.op == "+" else left - right


def depth(expression: str) -> int:
    level = best = 0
    for ch in expression:
        level += ch == "("
        level -= ch == ")"
        best = max(best, level)
    return best


def template_for(rng: random.Random, group: str, structure: str, max_ops: int) -> str:
    if structure == "simple":
        return "NoNoN" if group == "mixed" else "NoN"
    if structure == "chain":
        return "N" + "oN" * (rng.randint(3, max_ops) - 1)
    table = GROUPED if structure == "grouped" else NESTED
    options = [(t, w) for t, w in table if t.count("N") <= max_ops]
    return rng.choices([t for t, _ in options], [w for _, w in options])[0]


def fill_ops(rng: random.Random, template: str, group: str) -> str:
    n = template.count("o")
    if group != "mixed":
        ops = [SYMBOL[group]] * n
    else:
        combos = [c for c in MIXED_COMBOS if len(c) <= n]
        combo = sorted(rng.choice(combos))
        ops = combo + [rng.choice(combo) for _ in range(n - len(combo))]
        rng.shuffle(ops)
    it = iter(ops)
    return "".join(next(it) if ch == "o" else ch for ch in template)


def sample(rng: random.Random, group: str, structure: str, min_chars: int, max_chars: int) -> dict | None:
    rule = SPEC["operations"][group]
    template = fill_ops(rng, template_for(rng, group, structure, rule["max_operands"]), group)
    tree = parse(template)
    slots = leaves(tree)
    free = max_chars - (len(template) - len(slots))
    scale = rng.randint(1, max(1, free // len(slots)))
    for leaf in slots:
        leaf.digits = scale if rng.random() < 0.3 else rng.randint(1, scale)
    try:
        assign(tree, rng)
        expression = tree.render()
        answer = arith.evaluate(expression, LIMIT)
    except (arith.InexactDivision, OverflowError):
        return None
    if not min_chars <= len(expression) <= max_chars or depth(expression) > MAX_DEPTH:
        return None
    if group == "mixed" and len(set(ch for ch in expression if ch in "+-*/")) < 2:
        return None
    return {
        "expression": expression,
        "answer": str(answer),
        "operation": group,
        "structure": structure,
        "n_chars": len(expression),
        "n_operands": len(slots),
        "parenthesis_depth": depth(expression),
    }


def generate(n_per_cell: int, split: str, seed: int, ood: bool = False, seen: set | None = None) -> list[dict]:
    """`n_per_cell` examples for every (group, structure) whose partition is `split`."""
    rng = random.Random(seed)
    seen = set() if seen is None else seen
    out = []
    for group in GROUPS:
        cap = SPEC["operations"][group]["max_chars"]
        lo, hi = (cap + 1, cap * SPEC["ood_max_chars_multiplier"]) if ood else (1, cap)
        for structure in STRUCTURES:
            got = 0
            while got < n_per_cell:
                item = sample(rng, group, structure, lo, hi)
                if item is None:
                    continue
                key = canonical_key(item["expression"])
                if key in seen or partition(item["expression"]) != split:
                    continue
                seen.add(key)
                item["id"] = f"{split}{'-ood' if ood else ''}-{group}-{structure}-{got:06d}"
                item["prompt"] = item["expression"] + "="
                out.append(item)
                got += 1
    return out


def write(path: Path, items: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for item in items:
            f.write(json.dumps(item) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "data")
    parser.add_argument("--train-per-cell", type=int, default=60_000)
    parser.add_argument("--val-per-cell", type=int, default=25)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    public = [json.loads(line) for line in (ROOT / "benchmark/data/public.jsonl").open()]
    seen = {canonical_key(r["expression"]) for r in public}
    # validation first so train never reuses its expressions
    val = generate(args.val_per_cell, "validation", args.seed + 1, seen=seen)
    val_ood = generate(args.val_per_cell, "validation", args.seed + 2, ood=True, seen=seen)
    train = generate(args.train_per_cell, "train", args.seed, seen=seen)
    write(args.out / "val.jsonl", val)
    write(args.out / "val_ood.jsonl", val_ood)
    write(args.out / "train.jsonl", train)
    stats = {"train": len(train), "val": len(val), "val_ood": len(val_ood), "seed": args.seed}
    (args.out / "stats.json").write_text(json.dumps(stats, indent=1))
    print(stats)


if __name__ == "__main__":
    main()
