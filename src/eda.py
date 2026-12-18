import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import DATA_DIR, OUTPUT_DIR


def main():
    csv_path = DATA_DIR / "train.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"{csv_path} が見つかりません。")

    print(f"Reading first 15,000,000 rows from {csv_path} ...")
    df = pd.read_csv(
        csv_path,
        nrows=15_000_000,
        dtype={"acoustic_data": np.int16, "time_to_failure": np.float32},
    )

    # 最初の破壊（time_to_failure がジャンプする瞬間）のインデックスを自動検出
    ttf_vals = df["time_to_failure"].values
    fail_idx = int(np.argmax(np.diff(ttf_vals) > 1.0))
    print(f"Detected failure index: {fail_idx} ({fail_idx / 1e5:.2f} × 1e5)")

    seg_len = 150_000
    # 5か所の拡大区間 (start_idx, ラベル, ハイライト色)
    windows = [
        (0,                              "#1: Start (Before Failure)",       "gold"),
        (max(0, fail_idx - 1_250_000),   "#2: Pre-Failure (Foreshock Area)", "orange"),
        (max(0, fail_idx - seg_len // 2),"#3: Failure Moment (Jump!)",       "red"),
        (fail_idx + 1_500_000,           "#4: Post-Failure (Quiet)",         "limegreen"),
        (13_000_000,                     "#5: Later Recovery Cycle",         "violet"),
    ]

    fig, axes = plt.subplots(6, 2, figsize=(18, 21))

    sub = df.iloc[::100]
    x_top = sub.index.values / 1e5

    def plot_panel(ax, x, sig, ttf, title, use_symlog=False, spans=None):
        l1 = ax.plot(x, sig, color="tab:blue", alpha=0.75, linewidth=0.6, label="Acoustic Signal (Left)")
        if use_symlog:
            ax.set_yscale("symlog", linthresh=10.0)
            ax.set_ylabel("Acoustic Signal (symlog)", color="tab:blue")
        else:
            ax.set_ylabel("Acoustic Signal (linear)", color="tab:blue")
        if spans:
            for s, lbl, col in spans:
                ax.axvspan(s / 1e5, (s + seg_len) / 1e5, color=col, alpha=0.4)
                ax.text(s / 1e5, ax.get_ylim()[1] if not use_symlog else 800,
                        lbl.split(":")[0], color="black", fontsize=8, fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.15", facecolor=col, alpha=0.7))
        ax.set_xlabel("Sample Index (× 1e5 points)")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)

        ax_r = ax.twinx()
        l2 = ax_r.plot(x, ttf, color="crimson", linewidth=1.8, label="GT: Time to Failure [sec] (Right)")
        ax_r.set_ylabel("GT: Time to Failure (sec)", color="crimson")

        lines = l1 + l2
        ax.legend(lines, [l.get_label() for l in lines], loc="upper right", fontsize=8)

    # 1行目: 全体 (150 × 1e5 点) — 左: リニア / 右: symlog（5か所の位置をハイライト）
    plot_panel(axes[0, 0], x_top, sub["acoustic_data"], sub["time_to_failure"],
               "Full 150 × 1e5 points (Linear) — 5 Zoomed Regions Marked", use_symlog=False, spans=windows)
    plot_panel(axes[0, 1], x_top, sub["acoustic_data"], sub["time_to_failure"],
               "Full 150 × 1e5 points (Symlog Y-axis) — 5 Zoomed Regions Marked", use_symlog=True, spans=windows)

    # 2〜6行目: 5か所の拡大 (各 1.5 × 1e5 点) — 左: リニア / 右: symlog
    for row_idx, (start, label, _) in enumerate(windows, start=1):
        seg = df.iloc[start:start + seg_len]
        x_seg = seg.index.values / 1e5
        s_range = f"{start / 1e5:.2f}~{(start + seg_len) / 1e5:.2f} × 1e5"
        plot_panel(axes[row_idx, 0], x_seg, seg["acoustic_data"].values, seg["time_to_failure"].values,
                   f"{label} [{s_range}] (Linear + GT)", use_symlog=False)
        plot_panel(axes[row_idx, 1], x_seg, seg["acoustic_data"].values, seg["time_to_failure"].values,
                   f"{label} [{s_range}] (Symlog + GT)", use_symlog=True)

    plt.tight_layout()
    out_path = OUTPUT_DIR / "eda_waveform.png"
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved waveform plot to {out_path}")


if __name__ == "__main__":
    main()
