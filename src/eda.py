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

    fig, axes = plt.subplots(2, 1, figsize=(14, 7))

    # 上: 1,500万点（最初の地震発生を含む全体像）を100点おきに表示（横軸: ×10^5 点）
    sub = df.iloc[::100]
    x_top = sub.index.values / 1e5
    ax1 = axes[0]
    l1 = ax1.plot(x_top, sub["acoustic_data"], color="tab:blue", alpha=0.75, linewidth=0.7, label="Acoustic Signal (Left Axis)")
    ax1.set_xlabel("Sample Index (× 1e5 points)")
    ax1.set_ylabel("Acoustic Signal", color="tab:blue")
    ax1.set_title("First 150 × 1e5 points (~1 full earthquake cycle)")
    ax1.axvspan(0, 1.5, color="gold", alpha=0.35, label="Zoomed Range Below (0 ~ 1.5 × 1e5)")
    ax1.grid(True, alpha=0.3)

    ax2 = ax1.twinx()
    l2 = ax2.plot(x_top, sub["time_to_failure"], color="crimson", linewidth=2, label="GT: Time to Failure [sec] (Right Axis)")
    ax2.set_ylabel("GT: Time to Failure (sec)", color="crimson")
    ax2.set_ylim(-0.5, 12.5)

    lines = l1 + l2
    ax1.legend(lines, [l.get_label() for l in lines], loc="upper right", fontsize=9)

    # 下: 1サンプル分（1.5 × 10^5 点）の生波形（横軸を ×10^5 点で統一）
    seg = df.iloc[:150_000]
    x_bot = np.arange(len(seg)) / 1e5
    axes[1].plot(x_bot, seg["acoustic_data"].values, color="tab:blue", linewidth=0.5)
    axes[1].set_title(f"1 Segment = 1.5 × 1e5 points (GT at end: {seg['time_to_failure'].iloc[-1]:.3f} sec)")
    axes[1].set_xlabel("Sample Index (× 1e5 points)")
    axes[1].set_ylabel("Acoustic Signal")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    out_path = OUTPUT_DIR / "eda_waveform.png"
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved waveform plot to {out_path}")


if __name__ == "__main__":
    main()
