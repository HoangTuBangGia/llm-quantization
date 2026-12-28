"""Evaluate the uncompressed or a compressed cache and save the results to results/.

    uv run python scripts/run_eval.py                              # uncompressed
    uv run python scripts/run_eval.py --method simple --bits 8 4 2 # naive
    uv run python scripts/run_eval.py --method kivi --bits 8 4 2   # KIVI, custom settings
    uv run python scripts/run_eval.py --method kivi-orig --bits 4 2 # KIVI, authors' settings
    uv run python scripts/run_eval.py --method turbo --bits 4 3 2 --value-bits 2 # TurboQuant keys
"""

import argparse
import json
import platform
import subprocess
from functools import partial
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from kvcache_quant_vi.bias import remove_key_bias
from kvcache_quant_vi.cache import kivi_cache, kivi_original_cache, simple_cache
from kvcache_quant_vi.evaluate import memory_and_speed, needle_accuracy, perplexity
from kvcache_quant_vi.turbo import turbo_cache


def load_text(path: Path | None) -> str:
    if path is not None:
        return path.read_text(encoding="utf-8")
    from datasets import load_dataset

    data = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    return "".join(data["text"])


def git_commit() -> str:
    done = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True
    )
    return done.stdout.strip() or "unknown"


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure quality, memory and speed.")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    parser.add_argument(
        "--method",
        choices=["baseline", "simple", "kivi", "kivi-orig", "turbo"],
        default="baseline",
    )
    parser.add_argument(
        "--bits", type=int, nargs="+", default=[8, 4, 2], help="only for compressed caches"
    )
    parser.add_argument("--value-bits", type=int, help="separate bit width for values")
    parser.add_argument("--group", type=int, default=64, help="tokens compressed together")
    parser.add_argument(
        "--recent", type=int, default=0, help="newest tokens kept in FP16 (kivi only)"
    )
    parser.add_argument(
        "--rotate",
        choices=["none", "value", "both"],
        default="none",
        help="rotate before compressing (kivi only)",
    )
    parser.add_argument(
        "--outliers", type=int, default=0, help="outlier channels to separate (turbo only)"
    )
    parser.add_argument(
        "--no-sign-fix",
        action="store_true",
        help="turn off the 1-bit error correction (turbo only)",
    )
    parser.add_argument(
        "--remove-bias", action="store_true", help="subtract the key bias before compressing"
    )
    parser.add_argument("--contexts", type=int, nargs="+", default=[512, 2048, 4096])
    parser.add_argument("--windows", type=int, default=8, help="passages used for perplexity")
    parser.add_argument("--trials", type=int, default=10, help="needle trials")
    parser.add_argument("--text-file", type=Path, help="use this text file instead of WikiText-2")
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    if args.method != "kivi" and (args.recent or args.rotate != "none"):
        parser.error("--recent and --rotate require --method kivi")
    if args.method not in ("kivi", "simple") and args.group != 64:
        parser.error("--group requires --method kivi or simple")
    if args.method != "turbo" and (args.outliers or args.no_sign_fix):
        parser.error("--outliers and --no-sign-fix require --method turbo")
    if args.method == "baseline" and args.remove_bias:
        parser.error("--remove-bias requires a compressed method")
    if args.method in ("baseline", "simple") and args.value_bits:
        parser.error("--value-bits cannot be used with --method baseline or simple")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device).eval()
    if args.remove_bias and model.model.layers[0].self_attn.k_proj.bias is None:
        print(f"Skipped: {args.model} has no key bias to remove")
        return
    # verbose=False: the text exceeds the model's limit, but we split it up later.
    ids = tokenizer(load_text(args.text_file), return_tensors="pt", verbose=False).input_ids

    info = {
        "model": args.model,
        "dtype": str(dtype),
        "text": str(args.text_file or "wikitext-2-raw-v1/test"),
        "windows": args.windows,
        "trials": args.trials,
        "device": torch.cuda.get_device_name(0) if device == "cuda" else platform.processor(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "commit": git_commit(),
    }
    if args.method == "baseline":
        runs = {"baseline": DynamicCache}
    else:
        if args.method == "simple":
            make = partial(simple_cache, group=args.group)
        elif args.method == "kivi-orig":
            make = partial(kivi_original_cache, value_bits=args.value_bits)
        elif args.method == "turbo":
            make = partial(
                turbo_cache,
                value_bits=args.value_bits,
                outliers=args.outliers,
                sign_fix=not args.no_sign_fix,
            )
        else:
            make = partial(
                kivi_cache,
                group=args.group,
                recent=args.recent,
                value_bits=args.value_bits,
                rotate=args.rotate,
            )
        # Put non-default options in the name so results do not overwrite each other.
        extra = f"_v{args.value_bits}bit" if args.value_bits else ""
        extra += f"_g{args.group}" if args.group != 64 else ""
        extra += f"_r{args.recent}" if args.recent else ""
        extra += f"_rot-{args.rotate}" if args.rotate != "none" else ""
        extra += f"_o{args.outliers}" if args.outliers else ""
        extra += "_nosign" if args.no_sign_fix else ""
        extra += "_nobias" if args.remove_bias else ""
        runs = {f"{args.method}_{b}bit{extra}": partial(make, b) for b in args.bits}
        if args.remove_bias:
            runs = {name: remove_key_bias(run, model) for name, run in runs.items()}

    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"{args.model} | {info['device']} | {dtype}")
    print(
        f"{'method':<32} {'context':>8} {'perplexity':>11} {'needle':>8} "
        f"{'cache MiB':>10} {'token/s':>8}"
    )
    for name, make_cache in runs.items():
        out = args.out_dir / f"{name}_{args.model.split('/')[-1]}.json"
        results = []
        for context in args.contexts:
            row = {
                "context": context,
                "perplexity": perplexity(
                    model, ids, context, windows=args.windows, make_cache=make_cache
                ),
                "needle_accuracy": needle_accuracy(
                    model, tokenizer, ids, context, args.trials, make_cache
                ),
                **memory_and_speed(model, ids, context, make_cache=make_cache),
            }
            results.append(row)
            # Save after every row so an interrupted Kaggle session loses nothing.
            report = {"method": name, **info, "results": results}
            out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
            print(
                f"{name:<32} {context:>8} {row['perplexity']:>11.2f} "
                f"{row['needle_accuracy']:>8.0%} {row['cache_mib']:>10.1f} "
                f"{row['write_tokens_per_s']:>8.1f}",
                flush=True,
            )
    print(f"Saved to {args.out_dir}/")


if __name__ == "__main__":
    main()
