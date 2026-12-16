import torch
import torch.nn as nn


class LANLCNN1D(nn.Module):
    """
    (Batch, 7, 150) の音響統計波形から破壊までの残り時間 (time_to_failure) を予測する 1D-CNN。
    Residual 接続なしのシンプルなベースライン。今後ここを改造・拡張していく。
    """

    def __init__(self, in_channels: int = 7, dropout: float = 0.2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=7, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),  # 150 -> 75

            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),  # 75 -> 37

            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(4),  # 波形内の時間位置情報を4区間保持
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x)).squeeze(-1)
