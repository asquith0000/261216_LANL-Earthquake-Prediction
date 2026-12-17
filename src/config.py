from pathlib import Path
import os

# プロジェクトルート
ROOT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def detect_data_dir() -> Path:
    """実行環境（Kaggle / Colab / Local）に応じて train.csv があるディレクトリを自動判別する"""
    env_dir = os.environ.get("LANL_DATA_DIR", "").strip()
    candidates = [
        Path("/kaggle/input/LANL-Earthquake-Prediction"),
        Path("/kaggle/input/competitions/LANL-Earthquake-Prediction"),
        Path("/content/drive/MyDrive/lanl_earthquake/data"),
        ROOT_DIR / "data",
    ]
    if env_dir:
        candidates.insert(0, Path(env_dir))

    for p in candidates:
        if (p / "train.csv").exists():
            return p

    # Kaggle のマウントパスが異なる場合に備えて /kaggle/input 以下を自動探索
    kaggle_input = Path("/kaggle/input")
    if kaggle_input.exists():
        for found in kaggle_input.rglob("train.csv"):
            return found.parent

    return ROOT_DIR / "data"


DATA_DIR = detect_data_dir()

# LANL 固有の定数
SEGMENT_LEN = 150_000   # テストデータ1ファイルあたりの生波形点数
NUM_STEPS = 150         # 1D-CNN に入力する時間ステップ数 (1ステップ = 1,000点)
IN_CHANNELS = 7         # 各ステップの統計チャンネル数
SEED = 42
