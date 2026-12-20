"""Merge a LoRA adapter into its base model and convert the result to MLX 4-bit (D-022).

Runs on the Mac (CPU merge, no GPU training). Example:
  uv run --group demo --group rag python scripts/convert_mlx.py \
      --base Qwen/Qwen3-4B-Instruct-2507 --adapter ~/Downloads/adapters/coaching_dpo_v3 \
      --out models/mlx/coach-dpo-v3-4bit
Merged fp16 weights go to <out>-hf (gitignored with models/), then mlx_lm.convert quantizes them.
"""
import argparse
import shutil
from pathlib import Path


def merge(base: str, adapter: Path, merged_dir: Path) -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(model, str(adapter)).merge_and_unload()
    model.save_pretrained(merged_dir, safe_serialization=True)
    AutoTokenizer.from_pretrained(adapter if (adapter / "tokenizer_config.json").exists() else base).save_pretrained(merged_dir)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True)
    p.add_argument("--adapter", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--bits", type=int, default=4)
    a = p.parse_args()
    merged = a.out.with_name(a.out.name + "-hf")
    if not merged.exists():
        merge(a.base, a.adapter.expanduser(), merged)
    if a.out.exists():
        shutil.rmtree(a.out)
    from mlx_lm import convert

    convert(str(merged), mlx_path=str(a.out), quantize=True, q_bits=a.bits)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
