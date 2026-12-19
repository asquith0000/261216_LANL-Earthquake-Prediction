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
    p = argparse.ArgumentParser(description="Train LANL Earthquake Prediction Multi-Scale 1D-CNN (exp002)")
    p.add_argument("--data-dir", type=Path, default=DATA_DIR)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--train-stride", type=int, default=50_000, help="学習データの切り出しストライド（50,000で3倍増強）")
    p.add_argument("--val-ratio", type=float, default=0.2, help="検証に使う地震イベントの割合")
    p.add_argument("--smoke-test", action="store_true", help="ダミーデータで手元動作確認のみ行う")
    return p.parse_args()


def main():
    args = parse_args()
    seed_everything(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | Smoke test: {args.smoke_test} | lr={args.lr} | train_stride={args.train_stride}", flush=True)

    if args.smoke_test:
        X, y, eq_ids = make_smoke_test_data(num_samples=200)
        args.epochs = min(args.epochs, 5)
        unique_eqs = np.unique(eq_ids)
        val_eqs = unique_eqs[-max(1, int(len(unique_eqs) * args.val_ratio)):]
        val_mask = np.isin(eq_ids, val_eqs)
        X_train, y_train = X[~val_mask], y[~val_mask]
        X_val, y_val = X[val_mask], y[val_mask]
    else:
        sig, ttf = load_train_arrays(args.data_dir)
        # まず重複なし (150,000) で全地震イベント数を把握し、Train/Val の地震 ID を決める
        jump_positions = np.where(np.diff(ttf) > 1.0)[0]
        n_eqs = len(jump_positions) + 1
        n_val_eqs = max(1, int(n_eqs * args.val_ratio))
        val_eqs = np.arange(n_eqs - n_val_eqs, n_eqs)
        unique_eqs = np.arange(n_eqs)

        # Train は train_stride (50,000) で3倍増強、Val は本番と同じ重複なし (150,000) で厳密評価
        X_all_tr, y_all_tr, eq_tr = build_segments(sig, ttf, step_stride=args.train_stride)
        tr_mask = ~np.isin(eq_tr, val_eqs)
        X_train, y_train = X_all_tr[tr_mask], y_all_tr[tr_mask]

        X_all_va, y_all_va, eq_va = build_segments(sig, ttf, step_stride=SEGMENT_LEN)
        va_mask = np.isin(eq_va, val_eqs)
        X_val, y_val = X_all_va[va_mask], y_all_va[va_mask]

    print(f"Total earthquakes: {len(unique_eqs)} | Train samples: {len(X_train)} | Val samples: {len(X_val)}", flush=True)

    # チャンネルごとの標準化（Train の統計量のみ使用し、推論用に保存）
    ch_mean = X_train.mean(axis=(0, 2), keepdims=True)
    ch_std = X_train.std(axis=(0, 2), keepdims=True) + 1e-8
    X_train = (X_train - ch_mean) / ch_std
    X_val = (X_val - ch_mean) / ch_std

    train_loader = DataLoader(LANLDataset(X_train, y_train), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(LANLDataset(X_val, y_val), batch_size=args.batch_size * 2, shuffle=False)

    model = LANLCNN1D(in_channels=IN_CHANNELS, dropout=args.dropout).to(device)
    # 公式指標が MAE なので L1Loss を直接最適化！
    criterion = nn.L1Loss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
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
