"""Step-by-step reduction of an expression and its scratchpad trace."""

from __future__ import annotations

import re

NEG = "~"
TOKEN = re.compile(r"[0-9]+|[-+*/()]")


class InexactDivision(ValueError):
    pass


def tokenize(expression: str) -> list:
    """Numbers become ints, everything else stays a one-char string."""
    return [int(t) if t.isdigit() else t for t in TOKEN.findall(expression)]


def _innermost(tokens: list) -> tuple[int, int]:
    """Span (start, end) of the leftmost parenthesis group with no nested group."""
    open_at = None
    for i, t in enumerate(tokens):
        if t == "(":
            open_at = i
        elif t == ")":
            return open_at + 1, i
    return 0, len(tokens)


def _pick(tokens: list, start: int, end: int) -> int:
    """Index of the operator to apply next inside a flat span."""
    for ops in ("*/", "+-"):
        for i in range(start, end):
            if isinstance(tokens[i], str) and tokens[i] in ops:
                return i
    raise ValueError("no operator in span")


def apply(a: int, op: str, b: int) -> int:
    if op == "+":
        return a + b
    if op == "-":
        return a - b
    if op == "*":
        return a * b
    if b == 0 or a % b:
        raise InexactDivision(f"{a}/{b}")
    return a // b


def reduce_once(tokens: list) -> tuple[list, tuple[int, str, int, int]]:
    """Apply one operation; return new tokens and (a, op, b, result)."""
    start, end = _innermost(tokens)
    i = _pick(tokens, start, end)
    a, op, b = tokens[i - 1], tokens[i], tokens[i + 1]
    result = apply(a, op, b)
    new = tokens[: i - 1] + [result] + tokens[i + 2 :]
    if end - start == 3 and start > 0:
        new = new[: start - 1] + [result] + new[start + 2 :]
    return new, (a, op, b, result)


def steps(expression: str) -> list[tuple[list, tuple[int, str, int, int]]]:
    tokens = tokenize(expression)
    out = []
    while len(tokens) > 1:
        tokens, step = reduce_once(tokens)
        out.append((tokens, step))
    return out


def evaluate(expression: str, limit: int | None = None) -> int:
    """Exact value with the benchmark's semantics; raises on inexact division."""
    tokens = tokenize(expression)
    if len(tokens) == 1:
        return tokens[0]
    for tokens, (a, _, b, r) in steps(expression):
        if limit is not None and max(abs(a), abs(b), abs(r)) > limit:
            raise OverflowError(expression)
    return tokens[0]


class Trace:
    """Renders the scratchpad; `reverse` writes digits least significant first."""

    def __init__(self, reverse: bool):
        self.reverse = reverse

    def mag(self, n: int) -> str:
        s = str(n)
        return s[::-1] if self.reverse else s

    def num(self, n: int) -> str:
        return (NEG if n < 0 else "") + self.mag(abs(n))

    def expr(self, tokens: list) -> str:
        return "".join(self.num(t) if isinstance(t, int) else t for t in tokens)

    def body(self, a: int, op: str, b: int) -> str:
        m = self.mag
        if op in "+-":
            eb = b if op == "+" else -b
            x, y = abs(a), abs(eb)
            if (a >= 0) == (eb >= 0):
                return f"{m(x)}+{m(y)},{m(x + y)}"
            if x >= y:
                return f"{m(x)}>{m(y)},{m(x - y)}"
            return f"{m(x)}<{m(y)},{m(y - x)}"
        x, y = abs(a), abs(b)
        if op == "*":
            parts = [f"{m(x)}*{m(y)}"]
            total = 0
            for j, d in enumerate(reversed(str(y))):
                partial = x * int(d) * 10**j
                total += partial
                parts.append(f"|{m(partial)}" + (f",{m(total)}" if j else ""))
            return "".join(parts)
        parts = [f"{m(x)}/{m(y)}|" + ",".join(m(y * k) for k in range(1, 10))]
        r = 0
        for d in str(x):
            r = r * 10 + int(d)
            q = r // y
            r_out = r - q * y
            parts.append(f"|{m(r)}>{q}" + (f",{m(r_out)}" if q else ""))
            r = r_out
        parts.append(f"#{m(x // y)}")
        return "".join(parts)

    def render(self, expression: str) -> str:
        """Everything the model writes after `expression=`, without EOS."""
        out = [self.expr(tokenize(expression)) + ";"] if self.reverse else []
        history = steps(expression)
        for k, (tokens, (a, op, b, _)) in enumerate(history):
            work = f"[{self.num(a)}{op}{self.num(b)}:{self.body(a, op, b)}]"
            if k == len(history) - 1:
                out.append(f"{work}={tokens[0]}")
            else:
                out.append(f"{work}{self.expr(tokens)};")
        return "".join(out)


def answer_of(completion: str) -> str:
    return completion.rsplit("=", 1)[-1]
