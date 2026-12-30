"""Official evaluator with a larger generation budget (allowed by the teacher)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "benchmark"))
import evaluate as ev  # noqa: E402

# longest OOD trace in our validation is ~3.3k tokens
DEFAULT_MAX_NEW = 4096


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", type=Path, default=ROOT / "benchmark/data/public.jsonl")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW)
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    ev.MAX_NEW_TOKENS = args.max_new_tokens
    records = ev.read_jsonl(args.data)
    predictions, run = ev.generate_predictions(records, args.model, args.device, args.batch_size)
    run["generation"]["max_new_tokens"] = args.max_new_tokens
    metrics, scored = ev.score_records(records, predictions)
    report = {"benchmark_version": "1.0", "data": str(args.data), "run": run, **metrics}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    with (args.output / "predictions.jsonl").open("w") as f:
        for item in scored:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(json.dumps({"overall": metrics["overall"], "by_operation": {
        k: v["exact_match"] for k, v in metrics["by_operation"].items()}}, indent=1))


if __name__ == "__main__":
    main()
