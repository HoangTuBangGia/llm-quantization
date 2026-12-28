"""Đo bản gốc chưa nén và lưu kết quả vào results/."""

import argparse
import json
import platform
import subprocess
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from kvcache_quant_vi.evaluate import memory_and_speed, needle_accuracy, perplexity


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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--contexts", type=int, nargs="+", default=[512, 2048, 4096])
    parser.add_argument("--windows", type=int, default=8, help="số đoạn văn để tính perplexity")
    parser.add_argument("--trials", type=int, default=10, help="số lần thử tìm kim")
    parser.add_argument("--text-file", type=Path, help="dùng file văn bản riêng thay cho WikiText-2")
    parser.add_argument("--out", type=Path, help="nơi lưu kết quả")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device).eval()
    # verbose=False: văn bản dài hơn giới hạn của model, nhưng ta sẽ cắt nhỏ sau.
    ids = tokenizer(load_text(args.text_file), return_tensors="pt", verbose=False).input_ids

    report = {
        "method": "baseline",
        "model": args.model,
        "dtype": str(dtype),
        "text": str(args.text_file or "wikitext-2-raw-v1/test"),
        "windows": args.windows,
        "trials": args.trials,
        "device": torch.cuda.get_device_name(0) if device == "cuda" else platform.processor(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "commit": git_commit(),
        "results": [],
    }
    out = args.out or Path("results") / f"baseline_{args.model.split('/')[-1]}.json"
    out.parent.mkdir(parents=True, exist_ok=True)

    print(f"{args.model} | {report['device']} | {dtype}")
    print(f"{'context':>8} {'perplexity':>11} {'tìm kim':>8} {'cache MiB':>10} {'token/s':>8}")
    for context in args.contexts:
        row = {
            "context": context,
            "perplexity": perplexity(model, ids, context, windows=args.windows),
            "needle_accuracy": needle_accuracy(model, tokenizer, ids, context, args.trials),
            **memory_and_speed(model, ids, context),
        }
        report["results"].append(row)
        # Lưu sau mỗi dòng, để phiên Kaggle bị ngắt cũng không mất kết quả đã đo.
        out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(
            f"{context:>8} {row['perplexity']:>11.2f} {row['needle_accuracy']:>8.0%} "
            f"{row['cache_mib']:>10.1f} {row['write_tokens_per_s']:>8.1f}"
        )
    print(f"Đã lưu vào {out}")


if __name__ == "__main__":
    main()
