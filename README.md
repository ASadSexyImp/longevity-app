# 長寿予測アプリ (Longevity Predictor)

生活習慣シナリオから**期待寿命・健康期待寿命**を予測する Streamlit アプリ。
最終課題「機械学習モデルを搭載したアプリケーションの作成」用。

## 何をするアプリか

- **誰の・何のためのアプリか**: 自分の生活習慣（飲酒・運動不足・BMI・糖尿病）が長寿と
  どの関連があるか exploratory に知りたい人向け。マラソンや健康増進に関心のある人が
  「生活習慣をどう変えたら何歳まで生きられるか」を触って学べる。
- **入力**: 一人あたり飲酒量 / 身体活動不足率 / 平均 BMI / 糖尿病有病率
- **出力**: 期待寿命・健康期待寿命の予測値（RandomForest の木ごとのばらつき付き）、
  近い生活習慣の国々との比較表

## データ

- **出典**: World Health Organization (WHO) Global Health Observatory —
  https://www.who.int/data/gho （公的オープンデータ。WHO の利用規約に従い出典を明記）
- **内容**: 約 190 地域の国別指標（出生時期待寿命・健康期待寿命・飲酒・身体活動不足率・
  平均 BMI・糖尿病有病率）。各国の最新年を 1 行とした 187 行のテーブル。
- **取得**: `scripts/fetch_data.py` が WHO GHO API (OData) から自動取得して
  `data/country_dataset.csv` を生成する。

## モデル

- scikit-learn `RandomForestRegressor` を `train.py` の**自分のコードで学習・評価**
- GridSearchCV (5-fold KFold) でハイパーパラメータ最適化
- 評価（交差検証、187 地域）:
  - 期待寿命: MAE ≈ 3.9 年（ベースライン平均値予測 5.6 年）、R² ≈ 0.45
  - 健康期待寿命: MAE ≈ 3.4 年（ベースライン 4.6 年）
- 学習済みモデルの決定木構造は `scripts/export_model.py` で
  `model/forests.npz` + `model/metadata.json` （バージョン非依存の数値配列形式）に変換して同梱。
  **推論は sklearn ではなく自前 numpy コード**（app.py の `forest_predict`）で実行するため、
  実行環境の sklearn / numpy バージョンに依存しない。
  （pickle 形式の `bundle.joblib` はバージョン間互換性が保証されないため .gitignore 済み）

## 使い方

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# (任意) データを最新に更新して再学習
python scripts/fetch_data.py
python train.py
python scripts/export_model.py  # npz 形式に変換

# アプリ起動
streamlit run app.py
```

## デプロイ (Streamlit Community Cloud)

1. このリポジトリを GitHub に push
2. https://share.streamlit.io でリポジトリ連携
3. Main file path: `app.py` を指定して Deploy

## ファイル構成

```
app.py                    # Streamlit アプリ（モデル読み込み → 推論 → 表示）
train.py                  # モデルの学習・評価スクリプト
scripts/fetch_data.py     # WHO GHO API からのデータ取得
scripts/export_model.py   # 学習済みモデルを .npz に書き出し
data/country_dataset.csv  # 学習に使ったデータセット
data/country_names.py     # ISO3 → 日本語名マップ
model/forests.npz         # 学習済みモデル（決定木構造・数値配列形式）
model/metadata.json       # 特徴量名・国別データ・評価指標
requirements.txt
```

## 注意事項

- 本アプリは国レベルデータの相関モデルによる学習・娯楽用シミュレーターであり、
  医学的助言ではありません。
- 個人情報・業務データは含めていません。