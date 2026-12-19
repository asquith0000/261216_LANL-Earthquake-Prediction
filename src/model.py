import torch
import torch.nn as nn


class MultiScaleBlock1D(nn.Module):
    """
    3段階の時間幅（kernel_size = 3, 7, 15）を並列に見て合体する Multi-Scale ブロック。
    外れ値スパイクに強い GroupNorm を使用する。
    """

    def __init__(self, in_ch: int, out_ch_per_branch: int, num_groups: int = 8):
        super().__init__()
        self.b3 = nn.Conv1d(in_ch, out_ch_per_branch, kernel_size=3, padding=1)
        self.b7 = nn.Conv1d(in_ch, out_ch_per_branch, kernel_size=7, padding=3)
        self.b15 = nn.Conv1d(in_ch, out_ch_per_branch, kernel_size=15, padding=7)
        total_out = out_ch_per_branch * 3
        self.norm = nn.GroupNorm(num_groups=num_groups, num_channels=total_out)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.cat([self.b3(x), self.b7(x), self.b15(x)], dim=1)
        return self.act(self.norm(out))


class LANLCNN1D(nn.Module):
    """
    exp002: Multi-Scale 1D-CNN (k=3, 7, 15) + GroupNorm + Concat Pooling (Avg + Max)
    入力: (Batch, 12, 150) — Raw / Low(<50kHz) / Mid(50-300kHz) の対数圧縮包絡線
    """

    def __init__(self, in_channels: int = 12, dropout: float = 0.3):
        super().__init__()
        self.features = nn.Sequential(
            MultiScaleBlock1D(in_channels, out_ch_per_branch=16, num_groups=8),  # -> 48ch
            nn.MaxPool1d(2),                                                      # 150 -> 75
            MultiScaleBlock1D(48, out_ch_per_branch=32, num_groups=8),           # -> 96ch
            nn.MaxPool1d(2),                                                      # 75 -> 37
            nn.Conv1d(96, 128, kernel_size=3, padding=1),
            nn.GroupNorm(num_groups=8, num_channels=128),
            nn.GELU(),
        )
        # Concat Pooling: Avg(128) + Max(128) = 256
        self.head = nn.Sequential(
            nn.Linear(128 * 2, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.features(x)                       # (B, 128, 37)
        h_avg = h.mean(dim=2)                      # (B, 128) 全体のザワつき
        h_max = h.amax(dim=2)                      # (B, 128) 最大バースト
        h_cat = torch.cat([h_avg, h_max], dim=1)   # (B, 256) Concat Pooling
        return self.head(h_cat).squeeze(-1)
