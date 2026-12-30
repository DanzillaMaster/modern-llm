import argparse
import json
import platform
import time
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from data import build_prompt, load_split, predicted_answer
from decoding import Drafter, greedy_decode, speculative_decode

TARGET = "Qwen/Qwen3-4B"
DRAFT = "Qwen/Qwen3-0.6B"
MAX_NEW_TOKENS = 512


def sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def load(name: str, device: str, dtype: torch.dtype):
    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype, attn_implementation="sdpa").to(device).eval()
    # the checkpoint's sampling defaults must not reach generate()
    model.generation_config = GenerationConfig()
    return model


def run_method(method: str, target, drafters: dict, ids: torch.Tensor, max_new: int, eos: set[int]):
    """greedy, kN (eager draft) or cN (draft step as a CUDA graph), N = draft block length."""
    if method == "greedy":
        return greedy_decode(target, ids, max_new, eos)
    return speculative_decode(target, drafters[method[0]], ids, int(method[1:]), max_new, eos)


@torch.inference_mode()
def activation_check(model, ids: torch.Tensor) -> dict:
    """Largest |hidden state| per model: fp16 overflows past 65504."""
    out = model(input_ids=ids, output_hidden_states=True)
    peak = max(h.abs().max().item() for h in out.hidden_states)
    return {"max_abs_hidden": peak, "finite": bool(torch.isfinite(out.logits).all().item())}


def first_divergence(a: list[int], b: list[int]) -> int:
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


@torch.inference_mode()
def margin_at(model, prompt: list[int], prefix: list[int], device: str) -> dict:
    """Top-2 logit gap at the divergence step, replaying greedy decoding exactly."""
    cache = transformers.DynamicCache(config=model.config)
    logits = model(input_ids=torch.tensor([prompt], device=device), cache=cache, logits_to_keep=1).logits
    for token in prefix:
        logits = model(input_ids=torch.tensor([[token]], device=device), cache=cache).logits
    top = logits[0, -1].float().topk(2)
    return {"top1": top.indices[0].item(), "top2": top.indices[1].item(), "gap": (top.values[0] - top.values[1]).item()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["train", "test"], required=True)
    parser.add_argument("--methods", default="greedy,k1,k2,k4,k8")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--shard", default="0/1", help="i/n: every n-th example starting at i")
    parser.add_argument("--hf-check", action="store_true", help="compare greedy with target.generate()")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--target", default=TARGET)
    parser.add_argument("--draft", default=DRAFT)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = getattr(torch, args.dtype)
    methods = args.methods.split(",") if args.methods else []
    index, shards = map(int, args.shard.split("/"))
    examples = load_split(args.split)[: args.limit][index::shards]

    tokenizer = AutoTokenizer.from_pretrained(args.target)
    target = load(args.target, device, dtype)
    target_bytes = torch.cuda.memory_allocated() if device == "cuda" else 0
    draft = load(args.draft, device, dtype)
    draft_bytes = (torch.cuda.memory_allocated() - target_bytes) if device == "cuda" else 0
    eos = set(GenerationConfig.from_pretrained(args.target).eos_token_id)
    prompts = [build_prompt(tokenizer, e["question"]) for e in examples]
    # one fixed cache length per process keeps a single CUDA graph shape
    static_len = 64 * -(-(max(map(len, prompts)) + args.max_new_tokens + 16) // 64)
    drafters = {"k": Drafter(draft)}
    if any(m.startswith("c") for m in methods):
        drafters["c"] = Drafter(draft, static_len=static_len, compile=device == "cuda")

    probe = torch.tensor([prompts[0]], device=device)
    meta = {
        "target": args.target, "draft": args.draft, "split": args.split, "shard": args.shard, "examples": [e["index"] for e in examples],
        "methods": methods, "repeats": args.repeats, "draft_static_len": static_len, "max_new_tokens": args.max_new_tokens, "dtype": args.dtype,
        "device": torch.cuda.get_device_name() if device == "cuda" else device,
        "weights_bytes": {"target": target_bytes, "draft": draft_bytes},
        "activations": {"target": activation_check(target, probe), "draft": activation_check(draft, probe)},
        "versions": {"python": platform.python_version(), "torch": torch.__version__, "transformers": transformers.__version__},
        "eos": sorted(eos),
    }
    print(json.dumps(meta, indent=1), flush=True)

    # warm up kernels and the allocator before timing
    for method in methods:
        run_method(method, target, drafters, probe, 32, eos)
    sync()

    records = {m: [{"index": e["index"], "gold": e["answer"], "runs": []} for e in examples] for m in methods}
    memory = {m: [] for m in methods}
    for repeat in range(args.repeats):
        for method in methods:
            if device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            for prompt, record in zip(prompts, records[method]):
                ids = torch.tensor([prompt], device=device)
                sync()
                start = time.perf_counter()
                result = run_method(method, target, drafters, ids, args.max_new_tokens, eos)
                sync()
                seconds = time.perf_counter() - start
                if repeat == 0:
                    record["tokens"] = result.tokens
                    record["prompt_tokens"] = len(prompt)
                    record["prediction"] = predicted_answer(tokenizer.decode(result.tokens, skip_special_tokens=True))
                record["runs"].append({
                    "seconds": seconds, "same_tokens": result.tokens == record["tokens"],
                    "target_calls": result.target_calls, "draft_calls": result.draft_calls,
                    "proposed": result.proposed, "accepted": result.accepted,
                    "accepted_per_call": result.accepted_per_call if repeat == 0 else None,
                })
            memory[method].append(torch.cuda.max_memory_allocated() if device == "cuda" else 0)
            total = sum(r["runs"][-1]["seconds"] for r in records[method])
            print(f"repeat {repeat} {method}: {total:.1f}s", flush=True)

    divergences = []
    if "greedy" in records:
        for method in methods:
            if method == "greedy":
                continue
            for base, spec, prompt in zip(records["greedy"], records[method], prompts):
                if base["tokens"] != spec["tokens"]:
                    at = first_divergence(base["tokens"], spec["tokens"])
                    divergences.append({
                        "method": method, "index": base["index"], "position": at,
                        "greedy_token": base["tokens"][at] if at < len(base["tokens"]) else None,
                        "spec_token": spec["tokens"][at] if at < len(spec["tokens"]) else None,
                        "greedy_step": margin_at(target, prompt, base["tokens"][:at], device),
                    })

    hf = []
    if args.hf_check:
        config = GenerationConfig(do_sample=False, num_beams=1, max_new_tokens=args.max_new_tokens,
                                  eos_token_id=sorted(eos), pad_token_id=tokenizer.pad_token_id)
        for prompt, example in zip(prompts, examples):
            ids = torch.tensor([prompt], device=device)
            sync()
            start = time.perf_counter()
            reference = target.generate(ids, attention_mask=torch.ones_like(ids), generation_config=config)[0, len(prompt):].tolist()
            sync()
            hf_seconds = time.perf_counter() - start
            ours = records["greedy"][examples.index(example)]["tokens"] if "greedy" in records else greedy_decode(target, ids, args.max_new_tokens, eos).tokens
            hf.append({"index": example["index"], "match": ours == reference, "seconds": hf_seconds,
                       "tokens": len(reference), "position": first_divergence(ours, reference)})
        print(f"generate() match: {sum(h['match'] for h in hf)}/{len(hf)}", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    name = f"{args.split}_{index}of{shards}.json"
    (args.out / name).write_text(json.dumps(
        {"meta": meta, "records": records, "peak_bytes": memory, "divergences": divergences, "hf_check": hf}))
    print(f"saved {args.out / name}", flush=True)


if __name__ == "__main__":
    main()
