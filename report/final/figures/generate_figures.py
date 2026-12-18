"""
generate_figures.py
Sinh các biểu đồ bổ sung và chuyển đổi/cắt hình từ PDF cho bài thuyết trình Mini-GPT Tiếng Việt.
Đặt cùng thư mục với:
  - scaling_law_gpt_v1_bpe8192.png
  - data_scaling_scale7m.pdf
  - error_analysis_pos_v1_bpe8192_val.png
  - (tùy chọn) main.pdf để cắt Hình 1 trang 4
"""

import os
import shutil
import subprocess
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from PIL import Image

# ===== Bảng màu đồng bộ với style tham chiếu =====
NAVY = "#1B365D"
BLUE = "#2B6CB0"
LIGHT_BLUE = "#93C5FD"
GREEN = "#137333"
AMBER = "#B06000"
RED = "#B91C1C"
DARK_TEXT = "#1F2937"
MUTED_GRAY = "#4B5563"
GRID_COLOR = "#D1D5DB"

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Calibri", "Noto Sans", "DejaVu Sans", "Arial"]
plt.rcParams["axes.edgecolor"] = "#CBD5E1"
plt.rcParams["axes.linewidth"] = 0.9


def style_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.tick_params(colors=DARK_TEXT, labelsize=10.5)
    ax.set_axisbelow(True)


def convert_data_scaling_pdf(pdf_path="data_scaling_scale7m.pdf", out_png="data_scaling_scale7m.png"):
    """Chuyển data_scaling_scale7m.pdf sang PNG 300 DPI; fallback vẽ lại nếu máy không có pdftoppm."""
    if os.path.exists(pdf_path) and shutil.which("pdftoppm"):
        prefix = "_tmp_data_scaling"
        subprocess.run(["pdftoppm", "-png", "-r", "300", "-singlefile", pdf_path, prefix], check=True)
        tmp_png = prefix + ".png"
        if os.path.exists(tmp_png):
            shutil.move(tmp_png, out_png)
            print(f"[OK] Converted {pdf_path} -> {out_png}")
            return

    # Fallback: vẽ lại biểu đồ Data Scaling sát bản gốc
    fig, ax = plt.subplots(figsize=(6.8, 4.3), dpi=300)
    epochs = [0.56, 1.12, 2.24, 5.58]
    losses = [3.5028, 3.4986, 3.5173, 3.5493]
    labels = ["100% (3.503)", "50% (3.499)", "25% (3.517)", "10% (3.549)"]
    offsets = [(0, 12), (0, -18), (10, -16), (-10, -18)]

    ax.axvspan(4.0, 6.2, color="#FEF2F2", alpha=0.85, zorder=0)
    ax.axvline(4.0, color=RED, linestyle="--", linewidth=1.8, label="~4-epoch threshold (Muennighoff et al., 2023)")
    ax.plot(epochs, losses, marker="o", markersize=8, linewidth=2.4, color=BLUE,
            markeredgecolor="white", markeredgewidth=1.2, label="Observed Val Loss (last.pt)")

    for x, y, lbl, (dx, dy) in zip(epochs, losses, labels, offsets):
        ax.annotate(lbl, (x, y), xytext=(dx, dy), textcoords="offset points",
                    ha="center", fontsize=9.8, color=DARK_TEXT, fontweight="bold")

    ax.text(4.12, 3.559, "4 epochs", color=RED, fontsize=10.5, fontweight="bold")
    ax.set_xlim(0, 6.2)
    ax.set_ylim(3.486, 3.566)
    ax.set_xlabel("Training Epochs (D = 147.6M tokens, scale_7m)", fontsize=11, fontweight="bold", color=DARK_TEXT)
    ax.set_ylabel("Validation Loss (nats)", fontsize=11, fontweight="bold", color=DARK_TEXT)
    ax.set_title("Data Scaling on Vietnamese Wikipedia (scale_7m)", fontsize=12.5, fontweight="bold", color=NAVY, pad=10)
    ax.grid(True, linestyle="--", alpha=0.5, color=GRID_COLOR)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=9.5)
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[OK] Rendered fallback {out_png}")


def extract_or_draw_arch_fig(pdf_path="main.pdf", out_png="fig_arch_minigpt.png"):
    """Cắt Hình 1 từ trang 4 của main.pdf (300 DPI); fallback vẽ sơ đồ sạch nếu không có main.pdf."""
    if os.path.exists(pdf_path) and shutil.which("pdftoppm"):
        prefix = "_tmp_main_p4"
        subprocess.run(["pdftoppm", "-png", "-r", "300", "-f", "4", "-l", "4", "-singlefile", pdf_path, prefix], check=True)
        tmp_png = prefix + ".png"
        if os.path.exists(tmp_png):
            im = Image.open(tmp_png)
            w, h = im.size
            # Hình 1 nằm ở góc trên bên phải trang 4
            crop_box = (int(w * 0.505), int(h * 0.075), int(w * 0.90), int(h * 0.485))
            cropped = im.crop(crop_box)
            # Cắt sát viền trắng thừa
            bg = Image.new(cropped.mode, cropped.size, (255, 255, 255))
            diff = np.abs(np.array(cropped, dtype=int) - np.array(bg, dtype=int)).sum(axis=2)
            ys, xs = np.where(diff > 15)
            if len(xs) > 0 and len(ys) > 0:
                pad = 18
                x0 = max(0, xs.min() - pad)
                y0 = max(0, ys.min() - pad)
                x1 = min(cropped.width, xs.max() + pad)
                y1 = min(cropped.height, ys.max() + pad)
                cropped = cropped.crop((x0, y0, x1, y1))
            cropped.save(out_png)
            os.remove(tmp_png)
            print(f"[OK] Cropped Figure 1 from {pdf_path} -> {out_png} ({cropped.size})")
            return

    # Fallback: vẽ sơ đồ kiến trúc Mini-GPT sạch nếu chạy độc lập không có main.pdf
    fig, ax = plt.subplots(figsize=(4.4, 5.6), dpi=300)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 12.5)
    ax.axis("off")

    def draw_box(x, y, w, h, text, fc="#F8FAFC", ec=NAVY, tc=DARK_TEXT, bold=False, fs=9.2):
        rect = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.12,rounding_size=0.18",
                                       facecolor=fc, edgecolor=ec, linewidth=1.2)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=fs, color=tc, fontweight="bold" if bold else "normal")

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=1.2))

    # Khung lặp L = 8 khối
    block_frame = mpatches.FancyBboxPatch((0.7, 3.6), 6.8, 5.6, boxstyle="round,pad=0.1,rounding_size=0.2",
                                          facecolor="#FAFAFA", edgecolor=MUTED_GRAY, linewidth=1.1, linestyle="--")
    ax.add_patch(block_frame)
    ax.text(4.1, 9.35, "× L = 8 khối (Pre-Norm)", ha="center", va="bottom",
            fontsize=9.5, fontweight="bold", color=NAVY)

    draw_box(1.5, 0.3, 5.2, 0.72, "Chuỗi token x₁:T  (T ≤ 512)", fc="#FFFFFF", ec=NAVY, bold=True)
    draw_box(1.2, 1.45, 5.8, 0.72, "Token Embedding E ∈ ℝ^(V×C)", fc="#EBF4FF", ec=BLUE)
    draw_box(5.0, 2.55, 2.5, 0.62, "Pos. Emb. P", fc="#EBF4FF", ec=BLUE, fs=8.8)

    # Trong khối
    draw_box(1.5, 4.0, 5.2, 0.65, "LayerNorm", fc="#F1F5F9", ec=MUTED_GRAY)
    draw_box(1.2, 5.05, 5.8, 0.92, "Masked Multi-Head Attention\nH = 8, d_h = 64", fc="#FEF7E0", ec=AMBER, bold=True)
    draw_box(1.5, 6.45, 5.2, 0.65, "LayerNorm", fc="#F1F5F9", ec=MUTED_GRAY)
    draw_box(1.2, 7.5, 5.8, 0.85, "MLP: C → 4C → C (GELU)", fc="#E6F4EA", ec=GREEN, bold=True)

    # Đầu ra
    draw_box(1.5, 9.8, 5.2, 0.65, "LayerNorm cuối", fc="#F1F5F9", ec=MUTED_GRAY)
    draw_box(1.2, 10.8, 5.8, 0.68, "Linear Eᵀ (Weight Tying)", fc="#EBF4FF", ec=BLUE, bold=True)
    draw_box(1.2, 11.75, 5.8, 0.62, "softmax ⇒ Pθ(xₜ₊₁ | x≤ₜ)", fc="#FFFFFF", ec=NAVY, bold=True)

    for (y1, y2) in [(1.02, 1.45), (2.17, 4.0), (4.65, 5.05), (5.97, 6.45),
                     (7.1, 7.5), (8.35, 9.8), (10.45, 10.8), (11.48, 11.75)]:
        arrow(4.1, y1, 4.1, y2)
    arrow(5.0, 2.86, 4.1, 2.86)

    # Chú thích Ablation bên phải
    ax.text(7.8, 7.92, "→ SwiGLU", fontsize=8.8, style="italic", color=MUTED_GRAY, va="center")
    ax.text(7.8, 5.50, "→ RoPE xoay Q, K\n   (bỏ bảng P)", fontsize=8.5, style="italic", color=MUTED_GRAY, va="center")
    ax.text(7.8, 4.32, "→ RMSNorm", fontsize=8.8, style="italic", color=MUTED_GRAY, va="center")

    fig.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[OK] Rendered fallback {out_png}")


def draw_ablation_chart(out_png="fig_ablation_7m.png"):
    """Biểu đồ 2 panel (Val PPL & Throughput) cho Slide 9 — Ablation 7M."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.3, 4.7), dpi=300, gridspec_kw={"height_ratios": [1, 1]})
    fig.subplots_adjust(hspace=0.58)

    variants = ["LLaMA (cả ba)", "+ RoPE", "Baseline (GPT-2)"]
    ppls = [28.72, 28.73, 33.14]
    tputs = [78.8, 89.4, 99.3]

    # Panel A: Validation PPL
    colors_a = [BLUE, GREEN, NAVY]
    bars1 = ax1.barh(variants, ppls, height=0.52, color=colors_a)
    ax1.set_xlim(0, 41)
    ax1.set_title("A. Validation Perplexity ở cỡ 7M (thấp hơn là tốt hơn)",
                  loc="left", fontsize=11.5, fontweight="bold", color=NAVY, pad=8)
    ax1.set_xlabel("Validation PPL (ctx = 512)", fontsize=10, fontweight="bold", color=DARK_TEXT)
    ax1.grid(axis="x", linestyle="--", alpha=0.6, color=GRID_COLOR)
    style_axes(ax1)
    labels_a = ["28.72 (-13.3%)", "28.73 (-13.3%)", "33.14 (Baseline)"]
    for bar, lbl in zip(bars1, labels_a):
        ax1.text(bar.get_width() + 0.6, bar.get_y() + bar.get_height() / 2, lbl,
                 va="center", fontsize=10, fontweight="bold", color=DARK_TEXT)

    # Panel B: Throughput
    colors_b = [AMBER, BLUE, NAVY]
    bars2 = ax2.barh(variants, tputs, height=0.52, color=colors_b)
    ax2.set_xlim(0, 125)
    ax2.set_title("B. Thông lượng huấn luyện trên 1 GPU L4 (cao hơn là tốt hơn)",
                  loc="left", fontsize=11.5, fontweight="bold", color=NAVY, pad=8)
    ax2.set_xlabel("Throughput (k tokens/giây)", fontsize=10, fontweight="bold", color=DARK_TEXT)
    ax2.grid(axis="x", linestyle="--", alpha=0.6, color=GRID_COLOR)
    style_axes(ax2)
    labels_b = ["78.8k (-21% / -12% vs RoPE)", "89.4k (-10%)", "99.3k (Baseline)"]
    for bar, lbl in zip(bars2, labels_b):
        ax2.text(bar.get_width() + 1.5, bar.get_y() + bar.get_height() / 2, lbl,
                 va="center", fontsize=9.8, fontweight="bold", color=DARK_TEXT)

    fig.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[OK] Saved {out_png}")


def draw_sampling_chart(out_png="fig_sampling_comparison.png"):
    """Biểu đồ so sánh Dist-3 (đa dạng) và Rep-3 (tỷ lệ lặp) cho Slide 10."""
    fig, ax = plt.subplots(figsize=(6.3, 4.1), dpi=300)
    strategies = ["Greedy\n(T=0)", "Temp\n(T=0.8)", "Top-k\n(T=1.0, k=40)", "Top-p\n(T=1.0, p=0.9)"]
    dist3 = [15.6, 81.8, 86.6, 93.5]
    rep3 = [84.4, 18.2, 13.4, 6.5]

    x = np.arange(len(strategies))
    w = 0.35
    b1 = ax.bar(x - w / 2, dist3, width=w, color=NAVY, label="Distinct-3 (%, cao hơn là tốt hơn)")
    b2 = ax.bar(x + w / 2, rep3, width=w, color=RED, label="Rep-3 (%, thấp hơn là tốt hơn)")

    # Tô xanh thanh Top-p Dist-3 để nhấn mạnh chiến lược tốt nhất
    b1[-1].set_color(GREEN)

    for bar in b1:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.8,
                f"{bar.get_height():.1f}%", ha="center", va="bottom",
                fontsize=9.8, fontweight="bold", color=DARK_TEXT)
    for bar in b2:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.8,
                f"{bar.get_height():.1f}%", ha="center", va="bottom",
                fontsize=9.8, fontweight="bold", color=RED if bar.get_height() > 50 else DARK_TEXT)

    ax.set_xticks(x)
    ax.set_xticklabels(strategies, fontsize=10.2, fontweight="bold", color=DARK_TEXT)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Tỷ lệ (%)", fontsize=10.5, fontweight="bold", color=DARK_TEXT)
    ax.set_title("Độ đa dạng (Dist-3) vs. Thoái hóa lặp (Rep-3) — 20 prompt × 200 tok",
                 loc="left", fontsize=11.2, fontweight="bold", color=NAVY, pad=10)
    ax.grid(axis="y", linestyle="--", alpha=0.6, color=GRID_COLOR)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=False, fontsize=9.8)
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[OK] Saved {out_png}")


def draw_error_breakdown_chart(out_png="fig_error_breakdown.png"):
    """Biểu đồ 2 panel (PPL theo loại token & theo hạng tần suất) cho Slide 12."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.3, 4.9), dpi=300, gridspec_kw={"height_ratios": [1.3, 1.0]})
    fig.subplots_adjust(hspace=0.55)

    # Panel A: Theo loại token
    tok_types = [
        "Dấu câu / khoảng trắng",
        "Mảnh subword nối tiếp",
        "Kết thúc bài (EOS)",
        "Số / mốc thời gian",
        "Từ thường / đầu câu",
        "Tên riêng (giữa câu)",
    ]
    tok_ppls = [5.31, 8.46, 16.46, 19.19, 21.00, 44.70]
    colors_a = [LIGHT_BLUE, LIGHT_BLUE, BLUE, BLUE, NAVY, RED]
    bars1 = ax1.barh(tok_types, tok_ppls, height=0.58, color=colors_a)
    ax1.set_xlim(0, 56)
    ax1.set_title("A. Perplexity theo loại token (200 đoạn val = 102,400 token)",
                  loc="left", fontsize=11.2, fontweight="bold", color=NAVY, pad=7)
    ax1.grid(axis="x", linestyle="--", alpha=0.6, color=GRID_COLOR)
    style_axes(ax1)
    for bar, val in zip(bars1, tok_ppls):
        ax1.text(val + 0.9, bar.get_y() + bar.get_height() / 2, f"{val:.2f}",
                 va="center", fontsize=9.8, fontweight="bold",
                 color=RED if val > 40 else DARK_TEXT)

    # Panel B: Theo hạng tần suất
    ranks = [
        "Hạng 1–500 (61.1%)",
        "Hạng 501–2,000 (25.7%)",
        "Hạng 2,001–5,000 (10.6%)",
        "Hạng > 5,000 — hiếm (2.7%)",
    ]
    rank_ppls = [10.93, 24.82, 52.83, 132.75]
    colors_b = [GREEN, BLUE, AMBER, RED]
    bars2 = ax2.barh(ranks, rank_ppls, height=0.56, color=colors_b)
    ax2.set_xlim(0, 170)
    ax2.set_title("B. Perplexity theo hạng tần suất trên train.bin (đuôi dài)",
                  loc="left", fontsize=11.2, fontweight="bold", color=NAVY, pad=7)
    ax2.set_xlabel("Perplexity (PPL)", fontsize=10, fontweight="bold", color=DARK_TEXT)
    ax2.grid(axis="x", linestyle="--", alpha=0.6, color=GRID_COLOR)
    style_axes(ax2)
    for bar, val in zip(bars2, rank_ppls):
        extra = "  (12.1×)" if val > 100 else ""
        ax2.text(val + 2.2, bar.get_y() + bar.get_height() / 2, f"{val:.2f}{extra}",
                 va="center", fontsize=9.8, fontweight="bold",
                 color=RED if val > 100 else DARK_TEXT)

    fig.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[OK] Saved {out_png}")


if __name__ == "__main__":
    convert_data_scaling_pdf()
    extract_or_draw_arch_fig()
    draw_ablation_chart()
    draw_sampling_chart()
    draw_error_breakdown_chart()
    print("\nHoàn tất tạo tất cả các figure bổ sung!")
