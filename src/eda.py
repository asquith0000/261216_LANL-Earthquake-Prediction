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

FS = 4_000_000.0  # サンプリング周波数 4 MHz
# High (>300 kHz) は背景ノイズと判明したため除外し、Low と Mid の2帯域に絞る
BANDS = [
    ("Low (<50 kHz)",    (None, 50_000),    "tab:blue"),
    ("Mid (50-300 kHz)", (50_000, 300_000), "tab:green"),
]


def split_frequency_bands(sig: np.ndarray, fs: float = FS):
    """生波形を Low (<50 kHz) と Mid (50-300 kHz) の2帯域に分離する"""
    s = sig.astype(np.float32) - np.mean(sig, dtype=np.float32)
    out = []
    for name, (lo, hi), col in BANDS:
        if lo is None:
            sos = butter(4, hi, btype="lowpass", fs=fs, output="sos")
        else:
            sos = butter(4, [lo, hi], btype="bandpass", fs=fs, output="sos")
        filtered = sosfiltfilt(sos, s).astype(np.float32)
        out.append((name, filtered, col))
    return out


def compute_band_rms_overview(sig: np.ndarray, x_offset: int, chunk_size: int = 50_000, fs: float = FS):
    """チャンクごとに Low / Mid の RMS エネルギー推移を計算"""
    n_chunks = len(sig) // chunk_size
    x_centers = (x_offset + np.arange(n_chunks) * chunk_size + chunk_size // 2) / 1e5
    rms_dict = {name: np.zeros(n_chunks, dtype=np.float32) for name, _, _ in BANDS}
    for i in range(n_chunks):
        chunk = sig[i * chunk_size:(i + 1) * chunk_size]
        for name, f_sig, _ in split_frequency_bands(chunk, fs=fs):
            rms_dict[name][i] = np.sqrt(np.mean(f_sig ** 2))
    return x_centers, rms_dict


def plot_single_event(sig_all: np.ndarray, ttf_all: np.ndarray, fail_idx: int, event_num: int, out_path: Path):
    """1つの破壊イベントの前後 150 × 1e5 点について、6行×2列の詳細図を保存"""
    # 破壊の前後を含めて 15,000,000 点切り出し（EQ#1 は先頭 0 から開始して前回と揃える）
    if event_num == 1:
        win_start = 0
    else:
        win_start = max(0, fail_idx - 5_650_000)
    win_end = min(len(sig_all), win_start + 15_000_000)

    sig_win = sig_all[win_start:win_end]
    ttf_win = ttf_all[win_start:win_end]
    local_fail = fail_idx - win_start
    seg_len = 150_000

    # 5か所の拡大区間（win_start 基準のローカル座標）
    windows = [
        (0,                                       "#1: Start (Before Failure)",       "gold"),
        (max(0, local_fail - 1_250_000),          "#2: Pre-Failure (Foreshock Area)", "orange"),
        (max(0, local_fail - seg_len // 2),       "#3: Failure Moment (Jump!)",       "red"),
        (min(len(sig_win) - seg_len, local_fail + 1_500_000), "#4: Post-Failure (Quiet)", "limegreen"),
        (min(len(sig_win) - seg_len, 13_000_000), "#5: Later Recovery Cycle",         "violet"),
    ]

    fig, axes = plt.subplots(6, 2, figsize=(18, 21))
    x_top = (win_start + np.arange(0, len(sig_win), 100)) / 1e5
    sig_top = sig_win[::100]
    ttf_top = ttf_win[::100]

    def plot_raw_panel(ax, x, sig, ttf, title, spans=None):
        l1 = ax.plot(x, sig, color="tab:blue", alpha=0.75, linewidth=0.6, label="Acoustic Signal (Left)")
        ax.set_yscale("symlog", linthresh=10.0)
        ax.set_ylabel("Acoustic Signal (symlog)", color="tab:blue")
        if spans:
            for s, lbl, col in spans:
                gs = (win_start + s) / 1e5
                ax.axvspan(gs, gs + seg_len / 1e5, color=col, alpha=0.4)
                ax.text(gs, 800, lbl.split(":")[0], color="black", fontsize=8, fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.15", facecolor=col, alpha=0.7))
        ax.set_xlabel("Sample Index (× 1e5 points)")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)

        ax_r = ax.twinx()
        l2 = ax_r.plot(x, ttf, color="crimson", linewidth=1.8, label="GT: TTF [sec] (Right)")
        ax_r.set_ylabel("GT: Time to Failure (sec)", color="crimson")
        ax.legend(l1 + l2, [l.get_label() for l in l1 + l2], loc="upper right", fontsize=8)

    # 1行目: 左=全体(symlog) / 右=全体 Low & Mid RMS エネルギー
    plot_raw_panel(axes[0, 0], x_top, sig_top, ttf_top,
                   f"EQ #{event_num} Full 150 × 1e5 (Symlog) — Failure at {fail_idx/1e5:.2f} × 1e5", spans=windows)

    x_rms, rms_dict = compute_band_rms_overview(sig_win, x_offset=win_start, chunk_size=50_000)
    ax_f0 = axes[0, 1]
    l_bands = []
    for name, _, col in BANDS:
        l_bands += ax_f0.plot(x_rms, rms_dict[name], color=col, linewidth=1.3, alpha=0.9, label=name)
    ax_f0.set_yscale("log")
    ax_f0.set_xlabel("Sample Index (× 1e5 points)")
    ax_f0.set_ylabel("Band RMS Energy (log)")
    ax_f0.set_title(f"EQ #{event_num} — Low & Mid Frequency RMS Energy")
    ax_f0.grid(True, alpha=0.3)
    ax_f0_r = ax_f0.twinx()
    l_gt0 = ax_f0_r.plot(x_top, ttf_top, color="crimson", linewidth=1.8, label="GT: TTF (Right)")
    ax_f0_r.set_ylabel("GT: Time to Failure (sec)", color="crimson")
    ax_f0.legend(l_bands + l_gt0, [l.get_label() for l in l_bands + l_gt0], loc="upper right", fontsize=8)

    # 2〜6行目: 5か所の拡大（左=生波形 symlog / 右=Low & Mid 分離波形 symlog）
    for row_idx, (start, label, _) in enumerate(windows, start=1):
        sig_seg = sig_win[start:start + seg_len]
        ttf_seg = ttf_win[start:start + seg_len]
        x_seg = (win_start + start + np.arange(len(sig_seg))) / 1e5
        s_range = f"{(win_start + start)/1e5:.2f}~{(win_start + start + seg_len)/1e5:.2f} × 1e5"

        plot_raw_panel(axes[row_idx, 0], x_seg, sig_seg, ttf_seg,
                       f"{label} [{s_range}] (Raw Symlog + GT)")

        ax_b = axes[row_idx, 1]
        lines_b = []
        for name, f_sig, col in split_frequency_bands(sig_seg):
            lines_b += ax_b.plot(x_seg, f_sig, color=col, linewidth=0.5, alpha=0.75, label=name)
        ax_b.set_yscale("symlog", linthresh=5.0)
        ax_b.set_xlabel("Sample Index (× 1e5 points)")
        ax_b.set_ylabel("Filtered Signal (symlog)")
        ax_b.set_title(f"{label} — Low & Mid Frequency Bands")
        ax_b.grid(True, alpha=0.3)
        ax_b_r = ax_b.twinx()
        l_gt = ax_b_r.plot(x_seg, ttf_seg, color="crimson", linewidth=1.6, label="GT: TTF (Right)")
        ax_b_r.set_ylabel("GT: Time to Failure (sec)", color="crimson")
        ax_b.legend(lines_b + l_gt, [l.get_label() for l in lines_b + l_gt], loc="upper right", fontsize=8)

    plt.tight_layout()
    plt.savefig(out_path, dpi=130)
    plt.close()
    print(f"Saved {out_path}", flush=True)
    return x_rms, rms_dict, x_top, ttf_top


def main():
    csv_path = DATA_DIR / "train.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"{csv_path} が見つかりません。")

    # 最初の4回の破壊イベントを含む 1.6億行を読み込む（約30秒・省メモリ）
    print(f"Reading first 160,000,000 rows from {csv_path} ...", flush=True)
    df = pd.read_csv(
        csv_path,
        nrows=160_000_000,
        dtype={"acoustic_data": np.int16, "time_to_failure": np.float32},
    )
    sig_all = df["acoustic_data"].values
    ttf_all = df["time_to_failure"].values

    # すべての破壊イベント（time_to_failure が +1秒以上ジャンプする点）を検出
    fail_indices = np.where(np.diff(ttf_all) > 1.0)[0]
    print(f"Detected {len(fail_indices)} failure events: {[round(int(i)/1e5, 2) for i in fail_indices[:6]]} (× 1e5)", flush=True)

    target_events = fail_indices[:4]  # EQ #1 〜 EQ #4 の計4個体

    # 4個体すべての Low/Mid RMS を1枚で並べて比較するサマリー図も作成
    fig_sum, axes_sum = plt.subplots(len(target_events), 1, figsize=(15, 3.6 * len(target_events)))
    for idx, fail_idx in enumerate(target_events, start=1):
        out_file = OUTPUT_DIR / f"eda_eq{idx}.png"
        x_rms, rms_dict, x_top, ttf_top = plot_single_event(sig_all, ttf_all, int(fail_idx), idx, out_file)

        ax = axes_sum[idx - 1]
        l_bands = []
        for name, _, col in BANDS:
            l_bands += ax.plot(x_rms, rms_dict[name], color=col, linewidth=1.3, alpha=0.9, label=name)
        ax.set_yscale("log")
        ax.set_xlabel("Sample Index (× 1e5 points)")
        ax.set_ylabel("Band RMS (log)")
        ax.set_title(f"EQ #{idx} (Failure at {int(fail_idx)/1e5:.2f} × 1e5) — Low & Mid RMS Energy vs GT")
        ax.grid(True, alpha=0.3)
        ax_r = ax.twinx()
        l_gt = ax_r.plot(x_top, ttf_top, color="crimson", linewidth=1.8, label="GT: TTF (Right)")
        ax_r.set_ylabel("GT: TTF (sec)", color="crimson")
        ax.legend(l_bands + l_gt, [l.get_label() for l in l_bands + l_gt], loc="upper right", fontsize=8)

    plt.tight_layout()
    summary_path = OUTPUT_DIR / "eda_4events_summary.png"
    plt.savefig(summary_path, dpi=140)
    plt.close()
    print(f"Saved summary comparison to {summary_path}", flush=True)


if __name__ == "__main__":
    main()
