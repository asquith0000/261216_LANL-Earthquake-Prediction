from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from config import SEGMENT_LEN, NUM_STEPS


def waveform_to_multichannel(signal: np.ndarray, num_steps: int = NUM_STEPS) -> np.ndarray:
    """
    150,000点の生音響波形を (7, 150) の多チャンネル時系列に変換する。
    1ステップ = 1,000点ブロックごとの物理・統計量:
      0: mean, 1: std, 2: min, 3: max, 4: abs_mean, 5: q95, 6: q05
    """
    x = signal.astype(np.float32).reshape(num_steps, -1)  # (150, 1000)
    feats = np.stack(
        [
            x.mean(axis=1),
            x.std(axis=1),
            x.min(axis=1),
            x.max(axis=1),
            np.abs(x).mean(axis=1),
            np.quantile(x, 0.95, axis=1),
            np.quantile(x, 0.05, axis=1),
        ],
        axis=0,
    )  # (7, 150)
    return feats.astype(np.float32)


def load_train_arrays(data_dir: Path, cache_dir: Path | None = None):
    """
    train.csv を省メモリ（int16 / float32）で読み込む。
    2回目以降は .npy キャッシュから数秒で読み込める。
    """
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

    print(f"Reading {csv_path} (初回のみ1〜2分かかります) ...")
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
        # Kaggle の /kaggle/input は読み取り専用のためキャッシュ保存をスキップ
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
    → イベント単位で Train / Val を分けることで時系列リークを防ぐ！
    """
    n_total = len(sig)
    starts = np.arange(0, n_total - SEGMENT_LEN + 1, step_stride)

    X_list, y_list, eq_ids = [], [], []
    eq_id = 0
    prev_ttf = float(ttf[0])

    for s in starts:
        e = s + SEGMENT_LEN
        target_ttf = float(ttf[e - 1])
        # time_to_failure が急に増えたら「次の地震サイクル」に入ったサイン
        if target_ttf > prev_ttf + 1.0:
            eq_id += 1
        prev_ttf = target_ttf

        X_list.append(waveform_to_multichannel(sig[s:e]))
        y_list.append(target_ttf)
        eq_ids.append(eq_id)

    X = np.array(X_list, dtype=np.float32)       # (N, 7, 150)
    y = np.array(y_list, dtype=np.float32)       # (N,)
    eq_ids = np.array(eq_ids, dtype=np.int32)    # (N,)
    return X, y, eq_ids


def make_smoke_test_data(num_samples: int = 200):
    """データ未ダウンロード時に手元 CPU でパイプライン確認するためのダミーデータ"""
    rng = np.random.default_rng(42)
    X = rng.normal(0, 1, size=(num_samples, 7, NUM_STEPS)).astype(np.float32)
    # 仮想的な地震イベント 5個分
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
