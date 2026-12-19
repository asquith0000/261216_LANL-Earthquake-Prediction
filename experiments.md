# LANL Earthquake Prediction — 実験ログ

公式評価指標: **MAE**（破壊までの残り時間 `time_to_failure` の平均絶対誤差 [秒]）

| ID | 日付 | モデル | 変更点・仮説 | CV MAE | LB MAE | 考察・次の一手 |
| :--- | :--- | :--- | :--- | :---: | :---: | :--- |
| exp001 | 2026-12-17 | 1D-CNN (7ch×150) | 初期ベースライン（150,000点を150区間の統計波形に圧縮） | 3.3007 | Pub 1.929 / Priv 3.407 | 初回Submit成功！CV(3.30)とPrivate(3.40)が綺麗に連動。Epoch2以降で外れ値＆過学習により悪化 |
| exp002 | 2026-12-19 | Multi-Scale 1D-CNN (12ch×150) | Low/Mid帯域分離 + log1p + Multi-Scale(k=3,7,15) + GroupNorm + Concat Pooling + stride=50k | **2.4968** | **Pub 1.616 / Priv 2.551** | 大勝利！CV(-0.80)とPrivate(-0.86)が完全連動して銅メダル圏目前に到達！ |

---

## 改善アイデア（ロードマップ）
- [ ] **Step 1**: ベースライン（1D-CNN）でまず 1回 Submit してリーダーボードに載る
- [ ] **Step 2**: 地震イベント単位の **GroupKFold（5-fold CV）** にして CV と LB の相関を確認
- [ ] **Step 3**: 特徴チャンネル追加（FFT 周波数成分、ローリング標準偏差の尖度・歪度など）
- [ ] **Step 4**: **スペクトログラム画像 + 2D-CNN（ResNet / EfficientNet）** を組んで 1D-CNN とアンサンブル！
