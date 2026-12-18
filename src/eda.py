import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import DATA_DIR, OUTPUT_DIR

FS = 4_000_000.0  # サンプリング周波数 4 MHz (ナイキスト = 2 MHz)
BANDS = [
    ("Low (<50 kHz)",       (None, 50_000),      "tab:blue"),
    ("Mid (50-300 kHz)",    (50_000, 300_000),   "tab:green"),
    ("High (>300 kHz)",     (300_000, None),     "tab:orange"),
]


def split_frequency_bands(sig: np.ndarray, fs: float = FS):
    """生波形を 3つの周波数帯域 (Low / Mid / High) にバンドパス分離する"""
    s = sig.astype(np.float32) - np.mean(sig, dtype=np.float32)
    out = []
    for name, (lo, hi), col in BANDS:
        if lo is None:
            sos = butter(4, hi, btype="lowpass", fs=fs, output="sos")
        elif hi is None:
            sos = butter(4, lo, btype="highpass", fs=fs, output="sos")
        else:
            sos = butter(4, [lo, hi], btype="bandpass", fs=fs, output="sos")
        filtered = sosfiltfilt(sos, s).astype(np.float32)
        out.append((name, filtered, col))
    return out


def compute_band_rms_overview(sig: np.ndarray, chunk_size: int = 50_000, fs: float = FS):
    """全体 1,500万点をチャンクごとに 3帯域分離し、各帯域の RMS エネルギー推移を計算"""
    n_chunks = len(sig) // chunk_size
    x_centers = (np.arange(n_chunks) * chunk_size + chunk_size // 2) / 1e5
    rms_dict = {name: np.zeros(n_chunks, dtype=np.float32) for name, _, _ in BANDS}
    for i in range(n_chunks):
        chunk = sig[i * chunk_size:(i + 1) * chunk_size]
        for name, f_sig, _ in split_frequency_bands(chunk, fs=fs):
            rms_dict[name][i] = np.sqrt(np.mean(f_sig ** 2))
    return x_centers, rms_dict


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

    # 1行目: 左=全体 (symlog + GT) / 右=全体 3周波数帯の RMS エネルギー推移 (+ GT)
    plot_panel(axes[0, 0], x_top, sub["acoustic_data"], sub["time_to_failure"],
               "Full 150 × 1e5 points (Symlog) — 5 Zoomed Regions Marked", use_symlog=True, spans=windows)

    x_rms, rms_dict = compute_band_rms_overview(df["acoustic_data"].values, chunk_size=50_000)
    ax_f0 = axes[0, 1]
    l_bands = []
    for name, _, col in BANDS:
        l_bands += ax_f0.plot(x_rms, rms_dict[name], color=col, linewidth=1.2, alpha=0.85, label=name)
    ax_f0.set_yscale("log")
    ax_f0.set_xlabel("Sample Index (× 1e5 points)")
    ax_f0.set_ylabel("Band RMS Energy (log)")
    ax_f0.set_title("Full 150 × 1e5 — 3 Frequency Bands RMS Energy")
    ax_f0.grid(True, alpha=0.3)
    ax_f0_r = ax_f0.twinx()
    l_gt0 = ax_f0_r.plot(x_top, sub["time_to_failure"], color="crimson", linewidth=1.8, label="GT: TTF (Right)")
    ax_f0_r.set_ylabel("GT: Time to Failure (sec)", color="crimson")
    ax_f0.legend(l_bands + l_gt0, [l.get_label() for l in l_bands + l_gt0], loc="upper right", fontsize=8)

    # 2〜6行目: 左=生波形 (symlog + GT) / 右=3周波数帯に分離した波形 (symlog + GT)
    for row_idx, (start, label, _) in enumerate(windows, start=1):
        seg = df.iloc[start:start + seg_len]
        x_seg = seg.index.values / 1e5
        sig_seg = seg["acoustic_data"].values
        ttf_seg = seg["time_to_failure"].values
        s_range = f"{start / 1e5:.2f}~{(start + seg_len) / 1e5:.2f} × 1e5"

        plot_panel(axes[row_idx, 0], x_seg, sig_seg, ttf_seg,
                   f"{label} [{s_range}] (Raw Symlog + GT)", use_symlog=True)

        ax_b = axes[row_idx, 1]
        lines_b = []
        # 描画を軽くしつつピークを残すためそのまま描画（15万点）
        for name, f_sig, col in split_frequency_bands(sig_seg):
            lines_b += ax_b.plot(x_seg, f_sig, color=col, linewidth=0.5, alpha=0.65, label=name)
        ax_b.set_yscale("symlog", linthresh=5.0)
        ax_b.set_xlabel("Sample Index (× 1e5 points)")
        ax_b.set_ylabel("Filtered Signal (symlog)")
        ax_b.set_title(f"{label} — 3 Frequency Bands (Low / Mid / High)")
        ax_b.grid(True, alpha=0.3)
        ax_b_r = ax_b.twinx()
        l_gt = ax_b_r.plot(x_seg, ttf_seg, color="crimson", linewidth=1.6, label="GT: TTF (Right)")
        ax_b_r.set_ylabel("GT: Time to Failure (sec)", color="crimson")
        ax_b.legend(lines_b + l_gt, [l.get_label() for l in lines_b + l_gt], loc="upper right", fontsize=8)

    plt.tight_layout()
    out_path = OUTPUT_DIR / "eda_waveform.png"
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved waveform plot to {out_path}")


if __name__ == "__main__":
    main()
