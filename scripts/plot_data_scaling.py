"""Summarize and plot Data Scaling results for the scale_7m preset.

Reads the official full-validation evaluation JSONs and training monitor JSONs
under `results/`, exports machine- and human-readable summaries under
`results/data_scaling/`, and renders a crisp vector PDF plot for the final
ACL report (`report/final/figures/data_scaling_scale7m.pdf`).
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any


RUN_SPECS: tuple[dict[str, Any], ...] = (
    {
        "label": "100%",
        "fraction": 1.00,
        "data_version": "v1_bpe8192",
        "unique_tokens": 263_990_187,
        "val_json": "results/data_scaling/ds_scale7m_frac1.00_v1_bpe8192_val.json",
        "train_json": "results/train_ds_scale7m_frac1.00.json",
        "fallback_val_json": "results/scale_7m_v1_bpe8192_val.json",
        "fallback_train_json": "results/train_scaling_scale_7m_v1_bpe8192.json",
    },
    {
        "label": "50%",
        "fraction": 0.50,
        "data_version": "v1_bpe8192_frac0.50",
        "unique_tokens": 131_971_948,
        "val_json": "results/data_scaling/ds_scale7m_frac0.50_v1_bpe8192_val.json",
        "train_json": "results/train_ds_scale7m_frac0.50.json",
    },
    {
        "label": "25%",
        "fraction": 0.25,
        "data_version": "v1_bpe8192_frac0.25",
        "unique_tokens": 65_751_419,
        "val_json": "results/data_scaling/ds_scale7m_frac0.25_v1_bpe8192_val.json",
        "train_json": "results/train_ds_scale7m_frac0.25.json",
    },
    {
        "label": "10%",
        "fraction": 0.10,
        "data_version": "v1_bpe8192_frac0.10",
        "unique_tokens": 26_429_097,
        "val_json": "results/data_scaling/ds_scale7m_frac0.10_v1_bpe8192_val.json",
        "train_json": "results/train_ds_scale7m_frac0.10.json",
    },
)


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Required result file not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def collect_data_scaling_records(repo_root: Path) -> list[dict[str, Any]]:
    """Load and join official val evaluation and training monitor records."""
    records: list[dict[str, Any]] = []
    for spec in RUN_SPECS:
        val_path = repo_root / spec["val_json"]
        train_path = repo_root / spec["train_json"]
        if (
            not (val_path.exists() and train_path.exists())
            and "fallback_val_json" in spec
            and "fallback_train_json" in spec
        ):
            val_path = repo_root / spec["fallback_val_json"]
            train_path = repo_root / spec["fallback_train_json"]

        val_data = _load_json(val_path)
        train_data = _load_json(train_path)

        epochs = float(train_data["epochs"])
        total_tokens_seen = int(train_data["budget"]["total_tokens"])
        records.append(
            {
                "label": spec["label"],
                "fraction": spec["fraction"],
                "data_version": spec["data_version"],
                "run_id": train_data["run_id"],
                "model_name": val_data["model_name"],
                "unique_tokens": spec["unique_tokens"],
                "total_tokens_seen": total_tokens_seen,
                "epochs": epochs,
                "val_loss": float(val_data["avg_nll"]),
                "perplexity": float(val_data["perplexity"]),
                "bpc": float(val_data["bpc"]),
                "eval_tokens": int(val_data["num_tokens"]),
                "n_chars": int(val_data["n_chars"]),
                "monitor_best_val_loss": float(train_data["best_val_loss"]),
                "monitor_final_val_loss": float(train_data["final_val_loss"]),
                "hardware": val_data.get("hardware", train_data.get("gpu", "unknown")),
                "train_time_sec": float(train_data.get("train_time_sec", 0.0)),
                "git_commit": val_data.get("git_commit", train_data.get("git", {}).get("commit")),
            }
        )

    baseline_loss = next(r["val_loss"] for r in records if r["label"] == "100%")
    for rec in records:
        rec["delta_val_loss_vs_100"] = rec["val_loss"] - baseline_loss
    return sorted(records, key=lambda r: r["epochs"])


def format_summary_markdown(records: list[dict[str, Any]]) -> str:
    """Format Data Scaling summary records as a Markdown table."""
    lines = [
        "# Data Scaling Summary (`scale_7m`, $D = 147{,}587{,}072$ tokens, `val.bin`)",
        "",
        "| Subset | Unique Tokens | Epochs | Val Loss (nats) | Perplexity | BPC | Delta vs 100% | Monitor Best / Final | Hardware |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for rec in sorted(records, key=lambda r: -r["fraction"]):
        lines.append(
            f"| `{rec['label']}` | {rec['unique_tokens']:,} | {rec['epochs']:.2f} | "
            f"{rec['val_loss']:.4f} | {rec['perplexity']:.2f} | {rec['bpc']:.4f} | "
            f"{rec['delta_val_loss_vs_100']:+.4f} | "
            f"{rec['monitor_best_val_loss']:.4f} / {rec['monitor_final_val_loss']:.4f} | "
            f"`{rec['hardware']}` |"
        )
    return "\n".join(lines) + "\n"


def _pdf_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _circle_path(cx: float, cy: float, r: float) -> str:
    """Build a PDF circle path centered at (cx, cy) with radius r using 4 Bezier curves."""
    k = 0.5522847498 * r
    return "\n".join(
        [
            f"{cx + r:.2f} {cy:.2f} m",
            f"{cx + r:.2f} {cy + k:.2f} {cx + k:.2f} {cy + r:.2f} {cx:.2f} {cy + r:.2f} c",
            f"{cx - k:.2f} {cy + r:.2f} {cx - r:.2f} {cy + k:.2f} {cx - r:.2f} {cy:.2f} c",
            f"{cx - r:.2f} {cy - k:.2f} {cx - k:.2f} {cy - r:.2f} {cx:.2f} {cy - r:.2f} c",
            f"{cx + k:.2f} {cy - r:.2f} {cx + r:.2f} {cy - k:.2f} {cx + r:.2f} {cy:.2f} c",
        ]
    )


def _draw_text(
    cmds: list[str],
    x: float,
    y: float,
    text: str,
    *,
    font: str = "F1",
    size: float = 8.0,
    rgb: tuple[float, float, float] = (0.12, 0.12, 0.12),
    align: str = "left",
    rotate_ccw_90: bool = False,
) -> None:
    approx_w = len(text) * size * 0.50
    if not rotate_ccw_90:
        if align == "center":
            x = x - approx_w / 2.0
        elif align == "right":
            x = x - approx_w
        cmds.append(f"BT /{font} {size:.2f} Tf {rgb[0]:.3f} {rgb[1]:.3f} {rgb[2]:.3f} rg 1 0 0 1 {x:.2f} {y:.2f} Tm ({_pdf_escape(text)}) Tj ET")
    else:
        if align == "center":
            y = y - approx_w / 2.0
        cmds.append(f"BT /{font} {size:.2f} Tf {rgb[0]:.3f} {rgb[1]:.3f} {rgb[2]:.3f} rg 0 1 -1 0 {x:.2f} {y:.2f} Tm ({_pdf_escape(text)}) Tj ET")


def build_vector_pdf(records: list[dict[str, Any]], out_pdf: Path) -> None:
    """Render a clean, dependency-free vector PDF plot of val loss vs training epochs."""
    width, height = 340.0, 215.0
    x0, x1 = 48.0, 326.0
    y0, y1 = 38.0, 188.0
    xmin, xmax = 0.0, 6.2
    ymin, ymax = 3.485, 3.565

    def tx(val: float) -> float:
        return x0 + (val - xmin) / (xmax - xmin) * (x1 - x0)

    def ty(val: float) -> float:
        return y0 + (val - ymin) / (ymax - ymin) * (y1 - y0)

    cmds: list[str] = []

    # Shaded multi-epoch repetition zone (x >= 4.0)
    x_thresh = tx(4.0)
    cmds.append("q")
    cmds.append("0.992 0.942 0.942 rg")
    cmds.append(f"{x_thresh:.2f} {y0:.2f} {x1 - x_thresh:.2f} {y1 - y0:.2f} re f")
    cmds.append("Q")

    # Light dotted gridlines
    cmds.append("q 0.83 0.83 0.83 RG 0.6 w [1.5 2.0] 0 d")
    for xv in range(1, 7):
        px = tx(float(xv))
        cmds.append(f"{px:.2f} {y0:.2f} m {px:.2f} {y1:.2f} l S")
    for k in range(8):
        yv = 3.49 + k * 0.01
        py = ty(yv)
        cmds.append(f"{x0:.2f} {py:.2f} m {x1:.2f} {py:.2f} l S")
    cmds.append("Q")

    # Vertical dashed ~4-epoch threshold line
    cmds.append("q 0.84 0.15 0.16 RG 1.2 w [4 3] 0 d")
    cmds.append(f"{x_thresh:.2f} {y0:.2f} m {x_thresh:.2f} {y1:.2f} l S")
    cmds.append("Q")
    _draw_text(
        cmds,
        tx(4.08),
        ty(3.5585),
        "4 epochs",
        font="F2",
        size=7.2,
        rgb=(0.76, 0.12, 0.14),
    )

    # Axes frame and tick marks
    cmds.append("q 0.22 0.22 0.22 RG 0.8 w [] 0 d")
    cmds.append(f"{x0:.2f} {y0:.2f} {x1 - x0:.2f} {y1 - y0:.2f} re S")
    for xv in range(0, 7):
        px = tx(float(xv))
        cmds.append(f"{px:.2f} {y0:.2f} m {px:.2f} {y0 - 3.0:.2f} l S")
    for k in range(8):
        yv = 3.49 + k * 0.01
        py = ty(yv)
        cmds.append(f"{x0:.2f} {py:.2f} m {x0 - 3.0:.2f} {py:.2f} l S")
    cmds.append("Q")

    # Axis tick labels & titles
    for xv in range(0, 7):
        _draw_text(cmds, tx(float(xv)), y0 - 11.5, str(xv), font="F1", size=7.8, align="center")
    for k in range(8):
        yv = 3.49 + k * 0.01
        _draw_text(cmds, x0 - 5.0, ty(yv) - 2.6, f"{yv:.2f}", font="F1", size=7.6, align="right")

    _draw_text(
        cmds,
        (x0 + x1) / 2.0,
        11.0,
        "Training Epochs (D = 147.6M tokens, scale_7m)",
        font="F1",
        size=8.4,
        align="center",
    )
    _draw_text(
        cmds,
        12.5,
        (y0 + y1) / 2.0,
        "Validation Loss (nats)",
        font="F1",
        size=8.4,
        align="center",
        rotate_ccw_90=True,
    )
    _draw_text(
        cmds,
        (x0 + x1) / 2.0,
        197.0,
        "Data Scaling on Vietnamese Wikipedia (scale_7m)",
        font="F2",
        size=9.5,
        align="center",
        rgb=(0.08, 0.08, 0.08),
    )

    # Observed curve
    pts = [(tx(r["epochs"]), ty(r["val_loss"]), r) for r in sorted(records, key=lambda item: item["epochs"])]
    cmds.append("q 0.122 0.467 0.706 RG 1.8 w 1 J 1 j [] 0 d")
    path_ops = [f"{pts[0][0]:.2f} {pts[0][1]:.2f} m"]
    for px, py, _ in pts[1:]:
        path_ops.append(f"{px:.2f} {py:.2f} l")
    cmds.extend(path_ops)
    cmds.append("S Q")

    # Markers + non-overlapping point annotations
    label_offsets = {
        "100%": (-16.0, 9.5),
        "50%": (-8.0, -13.0),
        "25%": (6.0, -10.5),
        "10%": (-18.0, -20.0),
    }
    for px, py, rec in pts:
        cmds.append("q 0.122 0.467 0.706 rg 1 1 1 RG 0.9 w")
        cmds.append(_circle_path(px, py, 3.5))
        cmds.append("B Q")
        dx, dy = label_offsets[rec["label"]]
        _draw_text(
            cmds,
            px + dx,
            py + dy,
            f"{rec['label']} ({rec['val_loss']:.3f})",
            font="F1",
            size=7.4,
            rgb=(0.12, 0.12, 0.12),
        )

    # Compact top-left legend box (stops cleanly before x_thresh)
    lx0, ly0, lw, lh = 53.5, 154.0, 155.0, 29.0
    cmds.append("q 1 1 1 rg 0.80 0.80 0.80 RG 0.6 w [] 0 d")
    cmds.append(f"{lx0:.2f} {ly0:.2f} {lw:.2f} {lh:.2f} re B Q")
    # Legend item 1: blue line + marker
    cmds.append(f"q 0.122 0.467 0.706 RG 1.6 w {lx0 + 6:.2f} {ly0 + 21.0:.2f} m {lx0 + 20:.2f} {ly0 + 21.0:.2f} l S Q")
    cmds.append("q 0.122 0.467 0.706 rg 1 1 1 RG 0.7 w")
    cmds.append(_circle_path(lx0 + 13.0, ly0 + 21.0, 2.5))
    cmds.append("B Q")
    _draw_text(cmds, lx0 + 24.0, ly0 + 18.6, "Observed Val Loss (last.pt)", font="F1", size=6.7)
    # Legend item 2: red dashed line
    cmds.append(f"q 0.84 0.15 0.16 RG 1.1 w [3.5 2.5] 0 d {lx0 + 6:.2f} {ly0 + 8.5:.2f} m {lx0 + 20:.2f} {ly0 + 8.5:.2f} l S Q")
    _draw_text(cmds, lx0 + 24.0, ly0 + 6.1, "~4-epoch threshold (Muennighoff et al., 2023)", font="F1", size=6.6)

    stream_bytes = ("\n".join(cmds) + "\n").encode("latin-1")

    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        (
            f"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {width:.0f} {height:.0f}] "
            "/Resources << /Font << /F1 4 0 R /F2 5 0 R >> >> /Contents 6 0 R >>\nendobj\n"
        ).encode("ascii"),
        b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>\nendobj\n",
        b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>\nendobj\n",
        (
            f"6 0 obj\n<< /Length {len(stream_bytes)} >>\nstream\n".encode("ascii")
            + stream_bytes
            + b"endstream\nendobj\n"
        ),
    ]

    pdf_chunks = [b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n"]
    offsets = [0]
    for obj in objects:
        offsets.append(sum(len(chunk) for chunk in pdf_chunks))
        pdf_chunks.append(obj)

    xref_pos = sum(len(chunk) for chunk in pdf_chunks)
    xref_lines = [f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("ascii")]
    for off in offsets[1:]:
        xref_lines.append(f"{off:010d} 00000 n \n".encode("ascii"))
    trailer = (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_pos}\n%%EOF\n"
    ).encode("ascii")

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    out_pdf.write_bytes(b"".join(pdf_chunks + xref_lines + [trailer]))


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize and plot Data Scaling results for scale_7m.")
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parent.parent)
    args = parser.parse_args()

    repo_root = args.repo_root.resolve()
    records = collect_data_scaling_records(repo_root)

    ds_dir = repo_root / "results" / "data_scaling"
    ds_dir.mkdir(parents=True, exist_ok=True)

    summary_json = ds_dir / "data_scaling_scale7m_summary.json"
    summary_md = ds_dir / "data_scaling_scale7m_summary.md"
    results_pdf = ds_dir / "data_scaling_scale7m_v1_bpe8192.pdf"
    report_pdf = repo_root / "report" / "final" / "figures" / "data_scaling_scale7m.pdf"

    summary_json.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    summary_md.write_text(format_summary_markdown(records), encoding="utf-8")

    build_vector_pdf(records, report_pdf)
    shutil.copy2(report_pdf, results_pdf)

    print(f"Wrote: {summary_json}")
    print(f"Wrote: {summary_md}")
    print(f"Wrote: {report_pdf}")
    print(f"Wrote: {results_pdf}")


if __name__ == "__main__":
    main()
