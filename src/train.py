import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# `python src/train.py` でも `python train.py` でもインポートできるようにする
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import DATA_DIR, OUTPUT_DIR, SEED, IN_CHANNELS, SEGMENT_LEN
from dataset import LANLDataset, build_segments, load_train_arrays, make_smoke_test_data
from model import LANLCNN1D


def seed_everything(seed: int = SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args():
    p = argparse.ArgumentParser(description="Train LANL Earthquake Prediction 1D-CNN")
    p.add_argument("--data-dir", type=Path, default=DATA_DIR)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--stride", type=int, default=SEGMENT_LEN, help="切り出しストライド（小さくするとデータ増強）")
    p.add_argument("--val-ratio", type=float, default=0.2, help="検証に使う地震イベントの割合")
    p.add_argument("--smoke-test", action="store_true", help="ダミーデータで手元動作確認のみ行う")
    return p.parse_args()


def main():
    args = parse_args()
    seed_everything(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | Smoke test: {args.smoke_test}")

    if args.smoke_test:
        X, y, eq_ids = make_smoke_test_data(num_samples=200)
        args.epochs = min(args.epochs, 5)
    else:
        sig, ttf = load_train_arrays(args.data_dir)
        X, y, eq_ids = build_segments(sig, ttf, step_stride=args.stride)

    # 地震イベント単位で Train / Val 分割（時系列リーク防止）
    unique_eqs = np.unique(eq_ids)
    n_val_eqs = max(1, int(len(unique_eqs) * args.val_ratio))
    val_eqs = unique_eqs[-n_val_eqs:]
    val_mask = np.isin(eq_ids, val_eqs)
    train_mask = ~val_mask

    X_train, y_train = X[train_mask], y[train_mask]
    X_val, y_val = X[val_mask], y[val_mask]
    print(f"Total earthquakes: {len(unique_eqs)} | Train samples: {len(X_train)} | Val samples: {len(X_val)}")

    # チャンネルごとの標準化（Train の統計量のみ使用し、推論用に保存）
    ch_mean = X_train.mean(axis=(0, 2), keepdims=True)
    ch_std = X_train.std(axis=(0, 2), keepdims=True) + 1e-8
    X_train = (X_train - ch_mean) / ch_std
    X_val = (X_val - ch_mean) / ch_std

    train_loader = DataLoader(LANLDataset(X_train, y_train), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(LANLDataset(X_val, y_val), batch_size=args.batch_size * 2, shuffle=False)

    model = LANLCNN1D(in_channels=IN_CHANNELS).to(device)
    # 公式指標が MAE なので L1Loss を直接最適化！
    criterion = nn.L1Loss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_val_mae = float("inf")
    best_path = OUTPUT_DIR / "best_model.pt"

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_losses = []
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())
        scheduler.step()

        model.eval()
        val_preds, val_targets = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                val_preds.append(model(xb.to(device)).cpu().numpy())
                val_targets.append(yb.numpy())
        val_preds = np.concatenate(val_preds)
        val_targets = np.concatenate(val_targets)
        val_mae = float(np.mean(np.abs(val_preds - val_targets)))

        if val_mae < best_val_mae:
            best_val_mae = val_mae
            torch.save(model.state_dict(), best_path)

        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            print(f"Epoch {epoch:03d}/{args.epochs} | Train MAE: {np.mean(train_losses):.4f} | Val MAE: {val_mae:.4f}")

    # 正規化パラメータを保存（predict.py で使用）
    norm_stats = {"mean": ch_mean.tolist(), "std": ch_std.tolist(), "best_val_mae": best_val_mae}
    with open(OUTPUT_DIR / "norm_stats.json", "w", encoding="utf-8") as f:
        json.dump(norm_stats, f, indent=2)

    print(f"\nDone! Best Val MAE: {best_val_mae:.4f} sec | Saved to {best_path}")


if __name__ == "__main__":
    main()
