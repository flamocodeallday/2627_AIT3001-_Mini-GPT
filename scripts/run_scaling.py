import os
import sys
import json
import math
import time
import argparse
import subprocess
from typing import List, Dict, Any
import numpy as np
import torch
import matplotlib.pyplot as plt
from src.eval.base import DatasetBundle, evaluate_model, _get_git_info, _get_hardware_info
from src.eval.lstm import LSTMLM, LSTMConfig
from src.eval.gpt_adapter import GPTAdapter
from scripts.train_lstm import get_batch


# Đường so sánh phụ: Scaling trên LSTM (giữ lại để đối chiếu, ghi nhãn rõ lstm_aux)
LSTM_SCALING_PRESETS = [
    {"name": "lstm_xs", "num_layers": 1, "hidden_dim": 64},
    {"name": "lstm_s", "num_layers": 2, "hidden_dim": 128},
    {"name": "lstm_m", "num_layers": 2, "hidden_dim": 256},
    {"name": "lstm_l", "num_layers": 3, "hidden_dim": 384},
]


def plot_scaling_curve(records: list, out_png: str, arch: str):
    """
    Vẽ đồ thị Model Scaling L(N) trên thang log-log.
    Theo kế hoạch tuần 3 (mục 3.3): chỉ fit đường Power-Law khi có >= 4 điểm và ghi rõ số điểm fit.
    """
    non_emb = np.array([r["non_embedding_params"] for r in records], dtype=np.float64)
    val_loss = np.array([r["val_loss"] for r in records], dtype=np.float64)
    order = np.argsort(non_emb)
    non_emb = non_emb[order]
    val_loss = val_loss[order]
    sorted_records = [records[i] for i in order]

    plt.figure(figsize=(7, 5), dpi=150)
    plt.loglog(non_emb, val_loss, "o-", markersize=8, color="#1f77b4", label="Observed Val Loss (last.pt)")

    alpha_msg = "chưa fit (< 4 điểm)"
    if len(records) >= 4:
        log_n = np.log10(non_emb)
        log_l = np.log10(val_loss)
        slope, intercept = np.polyfit(log_n, log_l, 1)
        alpha = -slope
        n_grid = np.logspace(np.log10(non_emb.min() * 0.8), np.log10(non_emb.max() * 1.2), 100)
        l_fit = (10 ** intercept) * (n_grid ** slope)
        plt.loglog(
            n_grid,
            l_fit,
            "--",
            color="#d62728",
            linewidth=2,
            label=f"Power-law fit ({len(records)} điểm, $\\alpha_N = {alpha:.4f}$)",
        )
        alpha_msg = f"alpha_N = {alpha:.4f} ({len(records)} điểm)"

    for r in sorted_records:
        plt.annotate(
            r["name"],
            (r["non_embedding_params"], r["val_loss"]),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=9,
        )

    title_suffix = "GPT (Chính — D = 20×N_non-emb)" if arch == "gpt" else "LSTM (Đường so sánh phụ — lstm_aux)"
    plt.xlabel("Non-Embedding Parameters ($N_{\\text{non-emb}}$)", fontsize=11)
    plt.ylabel("Validation Cross-Entropy Loss (nats)", fontsize=11)
    plt.title(f"Model Scaling Law — {title_suffix}", fontsize=12, fontweight="bold")
    plt.grid(True, which="both", linestyle=":", alpha=0.6)
    plt.legend(frameon=True)
    plt.tight_layout()
    plt.savefig(out_png)
    plt.close()
    print(f"Đã lưu biểu đồ Scaling Law tại: {out_png} ({alpha_msg})")


def _run_gpt_scaling_orchestrator(ds: DatasetBundle, args) -> List[Dict[str, Any]]:
    """
    Điều phối Scaling GPT (Điểm 1 kế hoạch tuần 3):
    Gọi trực tiếp `src.train.train` với `configs/gpt/scaling.yaml` cho từng preset,
    sau đó đánh giá checkpoint cuối ngân sách (`last.pt`) bằng `evaluate_model` trên toàn bộ val.
    """
    try:
        from src.model import PRESETS, SCALING_LADDER  # type: ignore
        from src.train.checkpoint import gpt_model_builder  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "Không thể import src.model / src.train.checkpoint của TV2. "
            "Hãy đồng bộ từ nhánh main trước khi chạy --arch gpt."
        ) from exc

    selected = args.presets if args.presets else list(SCALING_LADDER[:3])
    for name in selected:
        if name not in PRESETS:
            raise ValueError(f"Preset '{name}' không có trong src.model.config.PRESETS: {list(PRESETS.keys())}")

    records: List[Dict[str, Any]] = []
    ckpt_root = args.ckpt_dir

    for name in selected:
        run_id = f"scaling_{name}_{ds.version}"
        last_ckpt = os.path.join(ckpt_root, run_id, "last.pt")

        t0 = time.time()
        if args.eval_only and os.path.exists(last_ckpt):
            print(f"\n>>> [EVAL-ONLY] Dùng checkpoint có sẵn: {last_ckpt}")
        else:
            cmd = [
                sys.executable,
                "-m",
                "src.train.train",
                "--config",
                args.gpt_config,
                "--preset",
                name,
                "--data_dir",
                args.data_dir,
                "--out_dir",
                ckpt_root,
                "--results_dir",
                args.save_dir,
                "--run_id",
                run_id,
            ]
            if args.max_steps_override is not None:
                cmd.extend(["--max_steps", str(args.max_steps_override)])
            if args.compile:
                cmd.append("--compile")
            if args.resume and os.path.exists(last_ckpt):
                cmd.extend(["--resume", last_ckpt])

            print(f"\n>>> [GPT Scaling] Gọi src.train.train cho preset '{name}':\n  {' '.join(cmd)}")
            subprocess.run(cmd, check=True)

        train_time_sec = round(time.time() - t0, 1)
        if not os.path.exists(last_ckpt):
            raise FileNotFoundError(f"Không tìm thấy checkpoint cuối ngân sách last.pt tại: {last_ckpt}")

        # Điểm 3 & 4: Đánh giá chính thức last.pt bằng evaluate_model trên toàn bộ val
        adapter = GPTAdapter.from_checkpoint(last_ckpt, model_builder=gpt_model_builder, name=name)
        metrics = evaluate_model(
            adapter,
            ds,
            split="val",
            ctx=args.ctx,
            max_tokens=args.eval_max_tokens,
            save_dir=args.save_dir,
        )
        n_non_emb = metrics.params["non_embedding_params"]
        tokens_seen = metrics.train_tokens or 0
        rec = {
            "arch": "gpt",
            "name": name,
            "checkpoint": last_ckpt,
            "total_params": metrics.params["total_params"],
            "non_embedding_params": n_non_emb,
            "tokens_seen": tokens_seen,
            "tokens_per_non_emb_param": round(tokens_seen / max(1, n_non_emb), 2) if tokens_seen else None,
            "approx_flops": 6 * n_non_emb * tokens_seen if tokens_seen else None,
            "val_loss": metrics.avg_nll,
            "val_ppl": metrics.perplexity,
            "val_bpc": metrics.bpc,
            "eval_tokens": metrics.num_tokens,
            "is_full_split": metrics.is_full_split,
            "tag": metrics.tag,
            "train_config": metrics.train_config,
            "hardware": metrics.hardware,
            "git_commit": metrics.git_commit,
            "git_dirty": metrics.git_dirty,
            "train_time_sec": train_time_sec,
        }
        records.append(rec)
        print(
            f"[GPT | {name:<10}] N_non_emb={n_non_emb:>10,} | D={tokens_seen:>11,} | "
            f"Val Loss={rec['val_loss']:.4f} | PPL={rec['val_ppl']:.2f} | BPC={rec['val_bpc']:.4f}"
        )

    # Tùy chọn ghép thêm checkpoint ngoài (ví dụ main_30m/last.pt của TV2) để đủ >= 4 điểm vẽ/fit
    for extra_spec in args.extra_gpt_ckpts:
        if "=" in extra_spec:
            extra_name, extra_path = extra_spec.split("=", 1)
        else:
            extra_name = os.path.basename(os.path.dirname(extra_spec)) or "gpt_extra"
            extra_path = extra_spec
        if not os.path.exists(extra_path):
            print(f"[Cảnh báo] Không tìm thấy extra checkpoint: {extra_path}, bỏ qua.")
            continue
        adapter = GPTAdapter.from_checkpoint(extra_path, model_builder=gpt_model_builder, name=extra_name)
        metrics = evaluate_model(
            adapter,
            ds,
            split="val",
            ctx=args.ctx,
            max_tokens=args.eval_max_tokens,
            save_dir=args.save_dir,
        )
        n_non_emb = metrics.params["non_embedding_params"]
        tokens_seen = metrics.train_tokens or 0
        records.append({
            "arch": "gpt",
            "name": extra_name,
            "checkpoint": extra_path,
            "total_params": metrics.params["total_params"],
            "non_embedding_params": n_non_emb,
            "tokens_seen": tokens_seen,
            "tokens_per_non_emb_param": round(tokens_seen / max(1, n_non_emb), 2) if tokens_seen else None,
            "approx_flops": 6 * n_non_emb * tokens_seen if tokens_seen else None,
            "val_loss": metrics.avg_nll,
            "val_ppl": metrics.perplexity,
            "val_bpc": metrics.bpc,
            "eval_tokens": metrics.num_tokens,
            "is_full_split": metrics.is_full_split,
            "tag": metrics.tag,
            "train_config": metrics.train_config,
            "hardware": metrics.hardware,
            "git_commit": metrics.git_commit,
            "git_dirty": metrics.git_dirty,
            "train_time_sec": 0.0,
        })

    return records


def _run_lstm_aux_scaling(ds: DatasetBundle, args) -> List[Dict[str, Any]]:
    """Vòng train riêng chỉ giữ cho đường so sánh phụ Scaling LSTM (lstm_aux)."""
    train_data = ds.get_split_tokens("train")
    records: List[Dict[str, Any]] = []
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for preset in LSTM_SCALING_PRESETS:
        if args.presets and preset["name"] not in args.presets:
            continue
        cfg = LSTMConfig(
            vocab_size=ds.vocab_size,
            embed_dim=preset["hidden_dim"],
            hidden_dim=preset["hidden_dim"],
            num_layers=preset["num_layers"],
            dropout=0.1,
            tie_weights=True,
        )
        model = LSTMLM(cfg, tokenizer_hash=ds.tokenizer_hash, name=preset["name"]).to(device)
        params = model.count_params()
        n_non_emb = params["non_embedding_params"]

        target_tokens = int(args.token_multiplier * n_non_emb)
        tokens_per_step = args.batch_size * args.grad_accum * args.ctx
        total_steps = args.max_steps_override or max(1, math.ceil(target_tokens / tokens_per_step))
        warmup_steps = max(1, int(args.warmup_ratio * total_steps))
        min_lr = args.lr * args.min_lr_ratio

        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
        t0 = time.time()
        model.train()
        for step in range(1, total_steps + 1):
            if step < warmup_steps:
                lr = args.lr * (step / warmup_steps)
            else:
                progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
                lr = min_lr + (args.lr - min_lr) * 0.5 * (1.0 + math.cos(math.pi * progress))
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            optimizer.zero_grad(set_to_none=True)
            for _ in range(args.grad_accum):
                xb, yb = get_batch(train_data, args.batch_size, args.ctx, device)
                _, loss, _ = model(xb, yb)
                (loss / args.grad_accum).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        train_time_sec = round(time.time() - t0, 1)
        tokens_seen = total_steps * tokens_per_step
        git_commit, git_dirty = _get_git_info()
        train_config = {
            "arch": "lstm_aux",
            "preset": preset["name"],
            "ctx": args.ctx,
            "batch_size": args.batch_size,
            "grad_accum": args.grad_accum,
            "lr": args.lr,
            "min_lr": min_lr,
            "warmup_steps": warmup_steps,
            "total_steps": total_steps,
            "token_multiplier": args.token_multiplier,
            "seed": args.seed,
        }
        metrics = evaluate_model(
            model,
            ds,
            split="val",
            ctx=args.ctx,
            max_tokens=args.eval_max_tokens,
            save_dir=None,
            train_tokens=tokens_seen,
            train_config=train_config,
        )
        records.append({
            "arch": "lstm_aux",
            "name": preset["name"],
            "total_params": params["total_params"],
            "non_embedding_params": n_non_emb,
            "tokens_seen": tokens_seen,
            "tokens_per_non_emb_param": round(tokens_seen / max(1, n_non_emb), 2),
            "approx_flops": 6 * n_non_emb * tokens_seen,
            "val_loss": metrics.avg_nll,
            "val_ppl": metrics.perplexity,
            "val_bpc": metrics.bpc,
            "eval_tokens": metrics.num_tokens,
            "is_full_split": metrics.is_full_split,
            "tag": metrics.tag,
            "train_config": train_config,
            "hardware": _get_hardware_info(),
            "git_commit": git_commit,
            "git_dirty": git_dirty,
            "train_time_sec": train_time_sec,
        })
    return records


def run_scaling_experiment(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    ds = DatasetBundle(args.data_dir)
    if args.arch == "gpt":
        records = _run_gpt_scaling_orchestrator(ds, args)
    else:
        records = _run_lstm_aux_scaling(ds, args)

    os.makedirs(args.save_dir, exist_ok=True)
    json_path = os.path.join(args.save_dir, f"scaling_{args.arch}_{ds.version}.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    print(f"\nĐã lưu bảng Scaling JSON tại: {json_path}")

    if len(records) >= 2:
        plot_scaling_curve(
            records,
            os.path.join(args.save_dir, f"scaling_law_{args.arch}_{ds.version}.png"),
            arch=args.arch,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Điều phối thí nghiệm Model Scaling Laws (GPT qua src.train.train / LSTM phụ)"
    )
    parser.add_argument("--arch", type=str, choices=["gpt", "lstm"], default="gpt")
    parser.add_argument("--data_dir", type=str, default="data/processed/v1_bpe8192")
    parser.add_argument("--gpt_config", type=str, default="configs/gpt/scaling.yaml")
    parser.add_argument("--presets", type=str, nargs="*", default=[], help="Danh sách preset cần chạy (mặc định: scale_1m scale_3m scale_7m)")
    parser.add_argument("--ckpt_dir", type=str, default="results/checkpoints")
    parser.add_argument("--extra_gpt_ckpts", type=str, nargs="*", default=[], help="Ghép thêm checkpoint có sẵn dạng name=path (vd: main_30m=results/checkpoints/gpt_main_30m/last.pt)")
    parser.add_argument("--eval_only", action="store_true", help="Bỏ qua train nếu last.pt đã tồn tại, chỉ đánh giá và vẽ đồ thị")
    parser.add_argument("--resume", action="store_true", help="Tự động --resume từ last.pt nếu đã có")
    parser.add_argument("--compile", action="store_true", help="Truyền --compile vào src.train.train")
    parser.add_argument("--ctx", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--min_lr_ratio", type=float, default=0.1)
    parser.add_argument("--warmup_ratio", type=float, default=0.03)
    parser.add_argument("--token_multiplier", type=float, default=20.0)
    parser.add_argument("--max_steps_override", type=int, default=None, help="Chỉ dùng để debug nhanh")
    parser.add_argument("--eval_max_tokens", type=int, default=None, help="Mặc định None = toàn bộ val")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save_dir", type=str, default="results")
    args = parser.parse_args()

    run_scaling_experiment(args)
