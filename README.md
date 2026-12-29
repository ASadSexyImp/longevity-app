# 長寿予測アプリ

国の環境と生活習慣シナリオから、期待寿命・健康期待寿命を予測するアプリです。

## やること

サイドバーで国の環境 (GDP・医療費) と生活習慣 (飲酒・運動・BMI など) を変えると、
モデルが「期待寿命」と「健康期待寿命」を予測します。
似た条件の国々の実データも見られるようにしています。

## データ

World Health Organization (WHO) Global Health Observatory
https://www.who.int/data/who

約 190 地域の国別指標 (出生時期待寿命・健康期待寿命・飲酒・身体活動不足率・
平均 BMI・糖尿病有病率) と、World Bank Open Data の経済指標。

## モデル

scikit-learn の RandomForestRegressor を使っています。
たくさんの決定木を作り、それぞれに予測をさせて、その中央値を返す方式です。

5-fold の交差検証で評価しています。データを5つに分け、4つで学習して残りの1つで試す、
というのを5回行い、その時の誤差 (MAE) を平均しています。

## 実行方法

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## ファイル構成

```
app.py                    # Streamlit アプリ
models/model.py            # モデルの学習・評価スクリプト
models/forests.npz         # 学習済みモデル (決定木構造)
models/metadata.json       # 特徴量名・国別データ・評価指標
scripts/fetch_data.py      # WHO GHO API からのデータ取得
data/country_dataset.csv   # 学習に使ったデータセット
data/country_names.py      # ISO3 → 日本語名マップ
requirements.txt
```

## 注意事項

- このアプリは国のレベルのデータの相関から予測するシミュレータで、
  個人の寿命を保証するものでも、医学的な助言でもありません。