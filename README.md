# LANL Earthquake Prediction (`.py` + Git 管理構成)

実験室での岩石破壊（人工地震）の音響センサー生波形（150,000点）から、**破壊までの残り時間（`time_to_failure`）** を予測する Kaggle コンペ用プロジェクトです。

- **コンペページ**: https://www.kaggle.com/competitions/LANL-Earthquake-Prediction
- **公式評価指標**: **MAE**（Mean Absolute Error）

---

## フォルダ構成

```text
261216_LANL Earthquake Prediction/
├─ .gitignore          # 大容量データ・モデル重みを除外
├─ README.md           # このガイド
├─ experiments.md      # 実験ログ（CV / LB スコアを記録）
├─ requirements.txt
└─ src/
   ├─ config.py        # パス・ハイパーパラメータ管理（Kaggle/Colab/Local自動判別）
   ├─ dataset.py       # 150,000点生波形の読み込み・150区間×7ch波形変換・リーク防止分割
   ├─ model.py         # 1D-CNN モデル（今後 2D-CNN 等をここに追加）
   ├─ train.py         # 学習・検証（--smoke-test でローカル即動作確認可）
   └─ predict.py       # テスト波形を推論して submission.csv を出力
```

---

## 開発〜実行ワークフロー（手元で編集 → クラウド GPU で学習）

### 1. 手元（Surface）でコードを書く & 動作確認
データ未ダウンロードでも、ダミー波形でパイプラインの動作確認ができます：
```powershell
python src/train.py --smoke-test
```
編集したら Git にコミットして GitHub（Private リポジトリ推奨）へ `git push` します。

### 2. Kaggle Notebook（または Colab GPU）で実行する
ノートブックには以下の数行だけ書けば OK です（データダウンロード不要な Kaggle Notebook が最速です）：

```python
# 初回だけ clone（2回目以降は !git pull だけ）
!git clone https://github.com/<あなたのID>/<リポジトリ名>.git repo
%cd repo

# 学習（Kaggle の /kaggle/input/LANL-Earthquake-Prediction を自動認識します）
!python src/train.py --epochs 30 --batch-size 64 --lr 1e-3

# 推論 & submission.csv 作成
!python src/predict.py
```

出力された `outputs/submission.csv` を Kaggle に Submit すれば本番採点（Late Submission）されます！
