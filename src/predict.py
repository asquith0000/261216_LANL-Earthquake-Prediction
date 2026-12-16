import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import DATA_DIR, OUTPUT_DIR, IN_CHANNELS
from dataset import waveform_to_multichannel
from model import LANLCNN1D


def parse_args():
    p = argparse.ArgumentParser(description="Generate Kaggle submission.csv for LANL Earthquake Prediction")
    p.add_argument("--data-dir", type=Path, default=DATA_DIR)
    p.add_argument("--weights", type=Path, default=OUTPUT_DIR / "best_model.pt")
    p.add_argument("--out", type=Path, default=OUTPUT_DIR / "submission.csv")
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    sub_template = args.data_dir / "sample_submission.csv"
    test_dir = args.data_dir / "test"
    if not sub_template.exists() or not test_dir.exists():
        raise FileNotFoundError(f"テストデータが見つかりません: {args.data_dir}")

    with open(OUTPUT_DIR / "norm_stats.json", encoding="utf-8") as f:
        stats = json.load(f)
    ch_mean = np.array(stats["mean"], dtype=np.float32)  # (1, 7, 1)
    ch_std = np.array(stats["std"], dtype=np.float32)

    model = LANLCNN1D(in_channels=IN_CHANNELS).to(device)
    model.load_state_dict(torch.load(args.weights, map_location=device))
    model.eval()

    sub = pd.read_csv(sub_template)
    preds = []

    with torch.no_grad():
        for seg_id in tqdm(sub["seg_id"], desc="Predicting test segments"):
            seg_df = pd.read_csv(test_dir / f"{seg_id}.csv", dtype={"acoustic_data": np.int16})
            feat = waveform_to_multichannel(seg_df["acoustic_data"].values)[None, :, :]  # (1, 7, 150)
            feat = (feat - ch_mean) / ch_std
            pred = model(torch.tensor(feat, dtype=torch.float32, device=device)).item()
            preds.append(max(0.0, pred))  # 残り時間は 0 以上

    sub["time_to_failure"] = preds
    sub.to_csv(args.out, index=False)
    print(f"Saved submission to {args.out} ({len(sub)} rows)")
    print(sub.head())


if __name__ == "__main__":
    main()
