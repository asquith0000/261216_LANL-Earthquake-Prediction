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

    # 上: 1,500万点（最初の地震発生を含む全体像）を100点おきに表示
    sub = df.iloc[::100]
    ax1 = axes[0]
    ax1.plot(sub.index, sub["acoustic_data"], color="tab:blue", alpha=0.75, linewidth=0.7)
    ax1.set_ylabel("Acoustic Signal", color="tab:blue")
    ax1.set_title("First 15,000,000 points (~1 full earthquake cycle)")
    ax1.grid(True, alpha=0.3)

    ax2 = ax1.twinx()
    ax2.plot(sub.index, sub["time_to_failure"], color="crimson", linewidth=2)
    ax2.set_ylabel("GT: Time to Failure (sec)", color="crimson")

    # 下: 1サンプル分（150,000点）の生波形
    seg = df.iloc[:150_000]
    axes[1].plot(seg["acoustic_data"].values, color="tab:blue", linewidth=0.5)
    axes[1].set_title(f"1 Segment = 150,000 points (GT at end: {seg['time_to_failure'].iloc[-1]:.3f} sec)")
    axes[1].set_xlabel("Sample index (0 ~ 150,000)")
    axes[1].set_ylabel("Acoustic Signal")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    out_path = OUTPUT_DIR / "eda_waveform.png"
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved waveform plot to {out_path}")


if __name__ == "__main__":
    main()
