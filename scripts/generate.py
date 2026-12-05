"""Generate text from a trained GPT checkpoint.

Examples
--------
    # one prompt, default sampling (temperature 0.8, top-k 50)
    python -m scripts.generate --ckpt checkpoints/gpt_main_30m_v1/last.pt --prompt "Việt Nam là"

    # greedy, several prompts from a file (one per line, '#' = comment), save JSONL for the report
    python -m scripts.generate --ckpt .../last.pt --prompts_file configs/prompts.txt --greedy \\
        --out results/samples/gpt_main_greedy.jsonl

    # nucleus sampling, 3 samples per prompt, reproducible
    python -m scripts.generate --ckpt .../last.pt --prompt "Nguyễn Du" --top_p 0.9 --top_k 0 \\
        --num_samples 3 --seed 1

Conventions
-----------
* The tokenizer is read from --data_dir (default data/processed/v1_bpe8192) and its hash MUST match
  ckpt["tokenizer_meta"]["tokenizer_hash"], otherwise the ids mean different things.
* By default the prompt is prefixed with <|endoftext|> (eos). In training, documents are separated by
  eos, so "eos + prompt" means "a new Wikipedia article starts with: prompt". Use --no_bos to disable.
* Generation stops at the first eos after the prompt (end of the article) unless --no_stop_at_eos.
* --temperature 0 or --greedy -> argmax; top-k / top-p are then ignored (see sample_next_token).
* --top_k 0 disables top-k; --top_p 1.0 disables top-p.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch

from src.data.pack import load_tokenizer
from src.model.gpt import GPT
from src.train.checkpoint import build_model_from_checkpoint, load_checkpoint
from src.train.data import load_meta, verify_tokenizer_hash


def pick_device(requested: str | None) -> torch.device:
    if requested:
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def read_prompts(args: argparse.Namespace) -> list[str]:
    prompts: list[str] = list(args.prompt or [])
    if args.prompts_file:
        for line in Path(args.prompts_file).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                prompts.append(line)
    if not prompts:
        raise SystemExit("No prompt given: use --prompt TEXT (repeatable) and/or --prompts_file FILE")
    return prompts


def load_model_and_tokenizer(ckpt_path: str | Path, data_dir: str | Path, device: torch.device) -> tuple[GPT, Any, dict[str, Any], dict[str, Any]]:
    """Rebuild the model from the checkpoint and load the matching tokenizer (hash-checked)."""
    ckpt = load_checkpoint(ckpt_path, map_location="cpu")
    model = build_model_from_checkpoint(ckpt).to(device).eval()

    data_dir = Path(data_dir)
    meta = load_meta(data_dir)
    data_hash = verify_tokenizer_hash(data_dir, meta)
    tok_meta = ckpt.get("tokenizer_meta") or {}
    ckpt_hash = tok_meta.get("tokenizer_hash")
    if ckpt_hash and ckpt_hash != data_hash:
        raise ValueError(
            f"Tokenizer mismatch: checkpoint was trained with {ckpt_hash[:12]}..., "
            f"{data_dir}/tokenizer.json is {data_hash[:12]}... (wrong --data_dir?)"
        )
    tok = load_tokenizer(data_dir / "tokenizer.json")
    info = {
        "ckpt": str(ckpt_path),
        "step": ckpt.get("step"),
        "val_loss": ckpt.get("val_loss"),
        "tokens_seen": (ckpt.get("train_args") or {}).get("tokens_seen", ckpt.get("tokens_seen")),
        "config": model.config.to_dict(),
        "arch": model.config.arch_tag,
        "data_version": meta.get("version"),
    }
    return model, tok, meta, info


@torch.no_grad()
def generate_one(
    model: GPT,
    tok: Any,
    prompt: str,
    *,
    eos_id: int,
    max_new_tokens: int,
    temperature: float,
    top_k: int | None,
    top_p: float | None,
    generator: torch.Generator,
    device: torch.device,
    add_bos: bool = True,
    stop_at_eos: bool = True,
) -> dict[str, Any]:
    prompt_ids = tok.encode(prompt)
    ids = ([eos_id] if add_bos else []) + prompt_ids
    if not ids:
        ids = [eos_id]  # empty prompt without bos: still need one token to condition on
    idx = torch.tensor([ids], dtype=torch.long, device=device)

    t0 = time.perf_counter()
    out = model.generate(idx, max_new_tokens, temperature=temperature, top_k=top_k, top_p=top_p, generator=generator)
    dt = time.perf_counter() - t0

    new_ids = out[0, len(ids):].tolist()
    hit_eos = False
    if stop_at_eos and eos_id in new_ids:
        new_ids = new_ids[: new_ids.index(eos_id)]
        hit_eos = True
    # Decode prompt + continuation together: a BPE/byte token may be half of a UTF-8 character,
    # so decoding the continuation alone can break the first character.
    full_text = tok.decode(prompt_ids + new_ids)
    prompt_text = tok.decode(prompt_ids)
    completion = full_text[len(prompt_text):] if full_text.startswith(prompt_text) else tok.decode(new_ids)
    return {
        "prompt": prompt,
        "completion": completion,
        "text": full_text,
        "n_prompt_tokens": len(prompt_ids),
        "n_new_tokens": len(new_ids),
        "stopped_at_eos": hit_eos,
        "seconds": round(dt, 3),
    }


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Generate text from a mini-GPT checkpoint")
    ap.add_argument("--ckpt", required=True, help="path to a checkpoint (.pt) saved by src.train.train")
    ap.add_argument("--data_dir", default="data/processed/v1_bpe8192", help="folder with tokenizer.json + meta.json")
    ap.add_argument("--prompt", action="append", help="prompt text (repeat the flag for several prompts)")
    ap.add_argument("--prompts_file", help="UTF-8 file, one prompt per line, '#' starts a comment")
    ap.add_argument("--max_new_tokens", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top_k", type=int, default=50, help="0 = off")
    ap.add_argument("--top_p", type=float, default=1.0, help="1.0 = off")
    ap.add_argument("--greedy", action="store_true", help="same as --temperature 0")
    ap.add_argument("--num_samples", type=int, default=1, help="samples per prompt")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no_bos", action="store_true", help="do not prefix the prompt with <|endoftext|>")
    ap.add_argument("--no_stop_at_eos", action="store_true", help="keep generating past <|endoftext|>")
    ap.add_argument("--device", help="cpu / cuda / mps (default: best available)")
    ap.add_argument("--out", help="write one JSON object per sample to this .jsonl file")
    ap.add_argument("--quiet", action="store_true", help="do not print samples to stdout")
    return ap


def main(argv: list[str] | None = None) -> list[dict[str, Any]]:
    args = build_parser().parse_args(argv)
    if args.max_new_tokens <= 0 or args.num_samples <= 0:
        raise SystemExit("--max_new_tokens and --num_samples must be positive")
    if args.greedy:
        args.temperature = 0.0
    if args.temperature < 0:
        raise SystemExit("--temperature must be >= 0")
    if not 0.0 < args.top_p <= 1.0:
        raise SystemExit("--top_p must be in (0, 1]")
    top_k = args.top_k if args.top_k and args.top_k > 0 else None
    top_p = args.top_p if args.top_p < 1.0 else None
    if args.temperature == 0.0:
        top_k = top_p = None  # greedy ignores them; keep the saved metadata honest
    if args.temperature == 0.0 and args.num_samples > 1:
        print("[warn] greedy decoding is deterministic: all samples will be identical", file=sys.stderr)

    device = pick_device(args.device)
    model, tok, meta, info = load_model_and_tokenizer(args.ckpt, args.data_dir, device)
    eos_id = int(meta["eos_id"])
    prompts = read_prompts(args)
    sampling = {
        "temperature": args.temperature, "top_k": top_k, "top_p": top_p, "max_new_tokens": args.max_new_tokens,
        "seed": args.seed, "bos": not args.no_bos, "stop_at_eos": not args.no_stop_at_eos,
    }
    if not args.quiet:
        print(f"# {info['ckpt']} | arch={info['arch']} | step={info['step']} | device={device}")
        print(f"# sampling: {json.dumps(sampling, ensure_ascii=False)}\n")

    generator = torch.Generator(device=device).manual_seed(args.seed)
    records: list[dict[str, Any]] = []
    for p_i, prompt in enumerate(prompts):
        for s_i in range(args.num_samples):
            rec = generate_one(
                model, tok, prompt, eos_id=eos_id, max_new_tokens=args.max_new_tokens,
                temperature=args.temperature, top_k=top_k, top_p=top_p, generator=generator, device=device,
                add_bos=not args.no_bos, stop_at_eos=not args.no_stop_at_eos,
            )
            rec = {"prompt_id": p_i, "sample_id": s_i, **rec, "sampling": sampling,
                   "ckpt": info["ckpt"], "step": info["step"], "arch": info["arch"]}
            records.append(rec)
            if not args.quiet:
                tag = f"[{p_i}.{s_i}]" if args.num_samples > 1 else f"[{p_i}]"
                end = " <eos>" if rec["stopped_at_eos"] else ""
                print(f"{tag} {rec['prompt']}│{rec['completion']}{end}\n")

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if not args.quiet:
            print(f"# wrote {len(records)} samples to {out}")
    return records


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Windows console: print Vietnamese correctly
    main()
