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

    fig, axes = plt.subplots(2, 2, figsize=(18, 8))

    sub = df.iloc[::100]
    x_top = sub.index.values / 1e5
    seg = df.iloc[:150_000]
    x_bot = np.arange(len(seg)) / 1e5

    def plot_panel(ax, x, sig, ttf, title, use_symlog=False, highlight_zoom=False):
        l1 = ax.plot(x, sig, color="tab:blue", alpha=0.75, linewidth=0.6, label="Acoustic Signal (Left)")
        if use_symlog:
            ax.set_yscale("symlog", linthresh=10.0)
            ax.set_ylabel("Acoustic Signal (symlog)", color="tab:blue")
        else:
            ax.set_ylabel("Acoustic Signal (linear)", color="tab:blue")
        if highlight_zoom:
            ax.axvspan(0, 1.5, color="gold", alpha=0.35, label="Zoomed Range (0~1.5)")
        ax.set_xlabel("Sample Index (× 1e5 points)")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)

        ax_r = ax.twinx()
        l2 = ax_r.plot(x, ttf, color="crimson", linewidth=2, label="GT: Time to Failure [sec] (Right)")
        ax_r.set_ylabel("GT: Time to Failure (sec)", color="crimson")

        lines = l1 + l2
        ax.legend(lines, [l.get_label() for l in lines], loc="upper right", fontsize=8)

    # 上段: 全体 (150 × 1e5 点) — 左: リニア / 右: 対数 (symlog)
    plot_panel(axes[0, 0], x_top, sub["acoustic_data"], sub["time_to_failure"],
               "Full 150 × 1e5 points (Linear)", use_symlog=False, highlight_zoom=True)
    plot_panel(axes[0, 1], x_top, sub["acoustic_data"], sub["time_to_failure"],
               "Full 150 × 1e5 points (Symlog Y-axis)", use_symlog=True, highlight_zoom=True)

    # 下段: 1セグメント拡大 (1.5 × 1e5 点) — 左: リニア / 右: 対数 (symlog) + 両方に GT 付き
    plot_panel(axes[1, 0], x_bot, seg["acoustic_data"].values, seg["time_to_failure"].values,
               "1 Segment = 1.5 × 1e5 points (Linear + GT)", use_symlog=False)
    plot_panel(axes[1, 1], x_bot, seg["acoustic_data"].values, seg["time_to_failure"].values,
               "1 Segment = 1.5 × 1e5 points (Symlog + GT)", use_symlog=True)

    plt.tight_layout()
    out_path = OUTPUT_DIR / "eda_waveform.png"
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved waveform plot to {out_path}")


if __name__ == "__main__":
    main()
