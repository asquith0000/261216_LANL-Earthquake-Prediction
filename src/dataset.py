from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt
import torch
from torch.utils.data import Dataset

from config import FS, IN_CHANNELS, SEGMENT_LEN, NUM_STEPS

# 昨日 EDA で発見した有効帯域（>300 kHz のホワイトノイズは除外）
_SOS_LOW = butter(4, 50_000, btype="lowpass", fs=FS, output="sos")
_SOS_MID = butter(4, [50_000, 300_000], btype="bandpass", fs=FS, output="sos")


def _block_envelope(sig_1d: np.ndarray, num_steps: int) -> np.ndarray:
    """1本の波形 (150,000,) を 150区間の包絡線 (4, 150) に変換し、log1p で対数圧縮する"""
    x = sig_1d.reshape(num_steps, -1)  # (150, 1000)
    abs_x = np.abs(x)
    feats = np.stack(
        [
            np.sqrt(np.mean(x ** 2, axis=1)),   # RMS エネルギー
            np.mean(abs_x, axis=1),             # 絶対値平均
            np.quantile(abs_x, 0.95, axis=1),   # 上位5%振幅
            np.max(abs_x, axis=1),              # 最大スパイク振幅
        ],
        axis=0,
    )
    # 対数圧縮 (log1p) で ±4,000 の大地震スパイクによる暴走を防ぐ
    return np.log1p(feats).astype(np.float32)


def waveform_to_multichannel(signal: np.ndarray, num_steps: int = NUM_STEPS) -> np.ndarray:
    """
    150,000点の生音響波形から、Raw / Low(<50kHz) / Mid(50-300kHz) の
    3波形 × 4包絡線特徴 = (12, 150) の対数圧縮済みテンソルを作成する。
    """
    s = signal.astype(np.float32)
    s = s - np.mean(s)
    s_low = sosfiltfilt(_SOS_LOW, s).astype(np.float32)
    s_mid = sosfiltfilt(_SOS_MID, s).astype(np.float32)

    return np.concatenate(
        [
            _block_envelope(s, num_steps),
            _block_envelope(s_low, num_steps),
            _block_envelope(s_mid, num_steps),
        ],
        axis=0,
    )  # (12, 150)


def load_train_arrays(data_dir: Path, cache_dir: Path | None = None):
    """train.csv を省メモリ（int16 / float32）で読み込む"""
    cache_dir = cache_dir or (data_dir.parent / "cache" if data_dir.parent.exists() else Path("cache"))
    sig_cache = cache_dir / "acoustic_data.npy"
    ttf_cache = cache_dir / "time_to_failure.npy"

    if sig_cache.exists() and ttf_cache.exists():
        print(f"Loading cached numpy arrays from {cache_dir} ...")
        return np.load(sig_cache, mmap_mode="r"), np.load(ttf_cache, mmap_mode="r")

    csv_path = data_dir / "train.csv"
    if not csv_path.exists():
        raise FileNotFoundError(
            f"{csv_path} が見つかりません。Kaggle Notebook で実行するか、data/ に train.csv を配置してください。"
        )

    print(f"Reading {csv_path} (初回のみ1〜2分かかります) ...", flush=True)
    df = pd.read_csv(
        csv_path,
        dtype={"acoustic_data": np.int16, "time_to_failure": np.float32},
    )
    sig = df["acoustic_data"].values
    ttf = df["time_to_failure"].values

    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.save(sig_cache, sig)
        np.save(ttf_cache, ttf)
    except OSError:
        pass

    return sig, ttf


def build_segments(
    sig: np.ndarray,
    ttf: np.ndarray,
    step_stride: int = SEGMENT_LEN,
):
    """
    長い連続波形から 150,000点ごとのセグメントを切り出し、
    地震イベント ID（time_to_failure がジャンプした箇所）も付与する。
    """
    n_total = len(sig)
    # すべての破壊イベント境界を先に正確に特定
    jump_positions = np.where(np.diff(ttf) > 1.0)[0]
    starts = np.arange(0, n_total - SEGMENT_LEN + 1, step_stride)

    X_list, y_list, eq_ids = [], [], []
    for s in starts:
        e = s + SEGMENT_LEN
        eq_id = int(np.searchsorted(jump_positions, e - 1))
        X_list.append(waveform_to_multichannel(sig[s:e]))
        y_list.append(float(ttf[e - 1]))
        eq_ids.append(eq_id)

    X = np.array(X_list, dtype=np.float32)       # (N, 12, 150)
    y = np.array(y_list, dtype=np.float32)       # (N,)
    eq_ids = np.array(eq_ids, dtype=np.int32)    # (N,)
    return X, y, eq_ids


def make_smoke_test_data(num_samples: int = 200):
    """データ未ダウンロード時に手元 CPU でパイプライン確認するためのダミーデータ"""
    rng = np.random.default_rng(42)
    X = rng.normal(0, 1, size=(num_samples, IN_CHANNELS, NUM_STEPS)).astype(np.float32)
    eq_ids = np.repeat(np.arange(5), num_samples // 5).astype(np.int32)
    y = rng.uniform(0.1, 15.0, size=(num_samples,)).astype(np.float32)
    return X, y, eq_ids


class LANLDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray | None = None):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = None if y is None else torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        if self.y is None:
            return self.X[idx]
        return self.X[idx], self.y[idx]
