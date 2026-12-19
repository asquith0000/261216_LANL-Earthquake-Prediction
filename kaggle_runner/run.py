import shutil
import subprocess
from pathlib import Path

REPO_URL = "https://github.com/asquith0000/261216_LANL-Earthquake-Prediction.git"
REPO_DIR = Path("/tmp/repo")
WORK_DIR = Path("/kaggle/working")

# 実行したいコマンド一覧（ここを変えて kaggle kernels push するだけ！）
COMMANDS = [
    ["python", "src/train.py", "--epochs", "40", "--batch-size", "64", "--lr", "3e-4", "--train-stride", "50000"],
    ["python", "src/predict.py"],
]

if REPO_DIR.exists():
    shutil.rmtree(REPO_DIR)

print(f">>> Cloning {REPO_URL} ...", flush=True)
subprocess.run(["git", "clone", "--depth", "1", REPO_URL, str(REPO_DIR)], check=True, timeout=60)
print(">>> Clone complete!", flush=True)

for cmd in COMMANDS:
    print(f"\n>>> Running: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=REPO_DIR, check=True)

# outputs/ にできた成果物（画像や submission.csv）を /kaggle/working へコピー
out_dir = REPO_DIR / "outputs"
if out_dir.exists():
    for f in out_dir.iterdir():
        if f.is_file():
            dst = WORK_DIR / f.name
            shutil.copy2(f, dst)
            print(f"Exported: {dst}", flush=True)
