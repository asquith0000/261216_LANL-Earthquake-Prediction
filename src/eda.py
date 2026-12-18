import sys
import time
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
BANDS = [
    ("Low (<50 kHz)",    (None, 50_000),    "tab:blue"),
    ("Mid (50-300 kHz)", (50_000, 300_000), "tab:green"),
]

# フィルタ係数は1回だけ事前計算
SOS_LIST = [
    (
        name,
        butter(4, hi, btype="lowpass", fs=FS, output="sos")
        if lo is None
        else butter(4, [lo, hi], btype="bandpass", fs=FS, output="sos"),
        col,
    )
    for name, (lo, hi), col in BANDS
]


def split_frequency_bands(sig: np.ndarray):
    s = sig.astype(np.float32) - np.mean(sig, dtype=np.float32)
    return [(name, sosfiltfilt(sos, s).astype(np.float32), col) for name, sos, col in SOS_LIST]


def compute_band_rms_overview(sig: np.ndarray, x_offset: int, chunk_size: int = 100_000):
    n_chunks = len(sig) // chunk_size
    x_centers = (x_offset + np.arange(n_chunks) * chunk_size + chunk_size // 2) / 1e5
    rms_dict = {name: np.zeros(n_chunks, dtype=np.float32) for name, _, _ in BANDS}
    for i in range(n_chunks):
        chunk = sig[i * chunk_size:(i + 1) * chunk_size]
        for name, f_sig, _ in split_frequency_bands(chunk):
            rms_dict[name][i] = np.sqrt(np.mean(f_sig ** 2))
    return x_centers, rms_dict


def plot_single_event(sig_win: np.ndarray, ttf_win: np.ndarray, win_start: int, fail_idx: int, event_num: int, out_path: Path):
    local_fail = fail_idx - win_start
    seg_len = 150_000
    plot_step = 5  # フィルタは4MHzフル解像度で計算し、描画のみ5点おきに間引いて高速化

    windows = [
        (0,                                       "#1: Start (Before Failure)",       "gold"),
        (max(0, local_fail - 1_250_000),          "#2: Pre-Failure (Foreshock Area)", "orange"),
        (max(0, local_fail - seg_len // 2),       "#3: Failure Moment (Jump!)",       "red"),
        (min(len(sig_win) - seg_len, local_fail + 1_500_000), "#4: Post-Failure (Quiet)", "limegreen"),
        (min(len(sig_win) - seg_len, 13_000_000), "#5: Later Recovery Cycle",         "violet"),
    ]

    fig, axes = plt.subplots(6, 2, figsize=(17, 20))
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

    plot_raw_panel(axes[0, 0], x_top, sig_top, ttf_top,
                   f"EQ #{event_num} Full 150 × 1e5 (Symlog) — Failure at {fail_idx/1e5:.2f} × 1e5", spans=windows)

    x_rms, rms_dict = compute_band_rms_overview(sig_win, x_offset=win_start, chunk_size=100_000)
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

    for row_idx, (start, label, _) in enumerate(windows, start=1):
        sig_seg = sig_win[start:start + seg_len]
        ttf_seg = ttf_win[start:start + seg_len]
        x_seg = (win_start + start + np.arange(0, len(sig_seg), plot_step)) / 1e5
        s_range = f"{(win_start + start)/1e5:.2f}~{(win_start + start + seg_len)/1e5:.2f} × 1e5"

        plot_raw_panel(axes[row_idx, 0], x_seg, sig_seg[::plot_step], ttf_seg[::plot_step],
                       f"{label} [{s_range}] (Raw Symlog + GT)")

        ax_b = axes[row_idx, 1]
        lines_b = []
        for name, f_sig, col in split_frequency_bands(sig_seg):
            lines_b += ax_b.plot(x_seg, f_sig[::plot_step], color=col, linewidth=0.5, alpha=0.75, label=name)
        ax_b.set_yscale("symlog", linthresh=5.0)
        ax_b.set_xlabel("Sample Index (× 1e5 points)")
        ax_b.set_ylabel("Filtered Signal (symlog)")
        ax_b.set_title(f"{label} — Low & Mid Frequency Bands")
        ax_b.grid(True, alpha=0.3)
        ax_b_r = ax_b.twinx()
        l_gt = ax_b_r.plot(x_seg, ttf_seg[::plot_step], color="crimson", linewidth=1.6, label="GT: TTF (Right)")
        ax_b_r.set_ylabel("GT: Time to Failure (sec)", color="crimson")
        ax_b.legend(lines_b + l_gt, [l.get_label() for l in lines_b + l_gt], loc="upper right", fontsize=8)

    fig.subplots_adjust(left=0.06, right=0.94, top=0.97, bottom=0.03, hspace=0.38, wspace=0.25)
    plt.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"Saved {out_path}", flush=True)
    return x_rms, rms_dict, x_top, ttf_top


def main():
    t0 = time.time()
    csv_path = DATA_DIR / "train.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"{csv_path} が見つかりません。")

    # チャンク読み込みで進捗を出しつつ、4イベント分の終了位置まで読んだら即打ち切り！
    chunk_size = 10_000_000
    sig_chunks, ttf_chunks = [], []
    fail_indices = []
    offset = 0
    prev_last_ttf = None
    target_n = 4
    stop_after = None

    print(f"Streaming {csv_path} in chunks of {chunk_size:,} ...", flush=True)
    for chunk in pd.read_csv(
        csv_path,
        chunksize=chunk_size,
        dtype={"acoustic_data": np.int16, "time_to_failure": np.float32},
    ):
        s = chunk["acoustic_data"].values
        t = chunk["time_to_failure"].values
        if prev_last_ttf is not None and (t[0] - prev_last_ttf) > 1.0:
            fail_indices.append(offset)
        jumps = np.where(np.diff(t) > 1.0)[0]
        for j in jumps:
            fail_indices.append(offset + int(j))

        prev_last_ttf = float(t[-1])
        sig_chunks.append(s)
        ttf_chunks.append(t)
        offset += len(s)
        print(f"  Read {offset/1e5:.0f} × 1e5 rows ({time.time()-t0:.1f}s) | failures found: {len(fail_indices)}", flush=True)

        if len(fail_indices) >= target_n and stop_after is None:
            stop_after = fail_indices[target_n - 1] + 10_000_000
        if stop_after is not None and offset >= stop_after:
            break

    sig_all = np.concatenate(sig_chunks)
    ttf_all = np.concatenate(ttf_chunks)
    del sig_chunks, ttf_chunks

    target_events = fail_indices[:target_n]
    print(f"Plotting {len(target_events)} events: {[round(i/1e5, 2) for i in target_events]} (× 1e5)", flush=True)

    fig_sum, axes_sum = plt.subplots(len(target_events), 1, figsize=(15, 3.6 * len(target_events)))
    for idx, fail_idx in enumerate(target_events, start=1):
        win_start = 0 if idx == 1 else max(0, fail_idx - 5_650_000)
        win_end = min(len(sig_all), win_start + 15_000_000)
        out_file = OUTPUT_DIR / f"eda_eq{idx}.png"
        x_rms, rms_dict, x_top, ttf_top = plot_single_event(
            sig_all[win_start:win_end], ttf_all[win_start:win_end], win_start, int(fail_idx), idx, out_file
        )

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
        ax_r.set_ylabel("GT: Time to Failure (sec)", color="crimson")
        ax.legend(l_bands + l_gt, [l.get_label() for l in l_bands + l_gt], loc="upper right", fontsize=8)

    fig_sum.subplots_adjust(left=0.06, right=0.94, top=0.96, bottom=0.04, hspace=0.42)
    summary_path = OUTPUT_DIR / "eda_4events_summary.png"
    plt.savefig(summary_path, dpi=130)
    plt.close(fig_sum)
    print(f"All done in {time.time()-t0:.1f}s! Saved {summary_path}", flush=True)


if __name__ == "__main__":
    main()
