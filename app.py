"""長寿予測アプリ — Streamlit フロントエンド.

WHO グローバル.health オブザバトリー (GHO) の国別データで学習した
RandomForest モデル (model/bundle.joblib) を読み込み、
「あなたの生活習慣シナリオ」に対する期待寿命・健康期待寿命を予測する。

実行: streamlit run app.py
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).resolve().parent / "model" / "bundle.joblib"

st.set_page_config(page_title="長寿予測アプリ", page_icon="🏃", layout="wide")


@st.cache_resource
def load_bundle() -> dict:
    return joblib.load(MODEL_PATH)


bundle = load_bundle()
FEATURES: list[str] = bundle["features"]
country_table = pd.DataFrame(bundle["country_table"])

# ---------- サイドバー: 入力 ----------
st.sidebar.header("🎚️ 生活習慣シナリオ")

PRESETS = {
    "カスタム": None,
    "🇯🇵 日本 (平均的な生活)": {"alcohol_l": 6.0, "inactivity": 25.0, "bmi": 24.0, "diabetes": 5.0},
    "🇮🇹 地中海型": {"alcohol_l": 9.0, "inactivity": 15.0, "bmi": 25.5, "diabetes": 7.0},
    "🛋️ 運動不足・肥満": {"alcohol_l": 8.0, "inactivity": 60.0, "bmi": 30.0, "diabetes": 15.0},
    "🏃 マラソン走者並の生活": {"alcohol_l": 4.0, "inactivity": 5.0, "bmi": 22.0, "diabetes": 4.0},
}

choice = st.sidebar.selectbox("プリセット", list(PRESETS.keys()))
defaults = PRESETS[choice] or {"alcohol_l": 5.0, "inactivity": 27.0, "bmi": 25.6, "diabetes": 15.0}


def slider(label: str, key: str, min_v: float, max_v: float, step: float, help_text: str) -> float:
    return st.sidebar.slider(label, min_value=min_v, max_value=max_v,
                             value=float(defaults[key]), step=step, help=help_text)


alcohol_l = slider("🍷 年間一人あたりアルコール消費量 (L)", "alcohol_l", 0.0, 25.0, 0.5,
                   "15歳以上の一人あたり純アルコール消費量。国データでは日本は約6L/年。")
inactivity = slider("🛋️ 身体活動不足率 (%)", "inactivity", 0.0, 80.0, 1.0,
                    "成人18歳以上で推奨される身体活動量に届いていない人の割合。")
bmi = slider("⚖️ 平均 BMI (kg/m²)", "bmi", 18.0, 40.0, 0.5,
             "体格指標。25以上で肥満・過体重のリスク。")
diabetes = slider("🩸 糖尿病有病率 (%)", "diabetes", 0.0, 40.0, 0.5,
                  "お住まいの環境・地域の糖尿病有病率の感覚値。")

user_input = np.array([[alcohol_l, inactivity, bmi, diabetes]])

# ---------- 予測 ----------
def predict_with_spread(model, X: np.ndarray) -> tuple[float, float, float]:
    """RandomForest の各決定木で予測し、中央値と 10-90 パーセンタイル帯を返す."""
    per_tree = np.array([est.predict(X)[0] for est in model.estimators_])
    return float(np.median(per_tree)), float(np.percentile(per_tree, 10)), float(np.percentile(per_tree, 90))


life_pred, life_lo, life_hi = predict_with_spread(bundle["models"]["life_exp"], user_input)
hale_pred, hale_lo, hale_hi = predict_with_spread(bundle["models"]["hale"], user_input)

# ---------- メイン画面 ----------
st.title("🏃 長寿予測アプリ")
st.caption(
    "あなたの生活習慣シナリオから、WHO の国別データで学習したモデルが"
    "「期待寿命」と「健康期待寿命」を予測します。"
)

c1, c2 = st.columns(2)
with c1:
    st.metric("予測 期待寿命", f"{life_pred:.1f} 歳",
              help=f"モデルのばらつき (10–90%): {life_lo:.1f}–{life_hi:.1f} 歳")
    st.progress(min(max(life_pred / 90, 0), 1.0))
with c2:
    st.metric("予測 健康期待寿命 (HALE)", f"{hale_pred:.1f} 歳",
              help=f"モデルのばらつき (10–90%): {hale_lo:.1f}–{hale_hi:.1f} 歳")
    st.progress(min(max(hale_pred / 90, 0), 1.0))

st.info(
    f"📏 予測の幅はモデル木ごとのばらつき (10–90パーセンタイル) です。"
    f"期待寿命 {life_lo:.1f}–{life_hi:.1f} 歳 / 健康期待寿命 {hale_lo:.1f}–{hale_hi:.1f} 歳"
)

# ---------- 類似の国と比較 ----------
st.subheader("🌍 近い生活習慣の国々は?")
feat_cols = FEATURES
z = country_table[feat_cols].to_numpy()
scale = z.std(axis=0) + 1e-9
dist = np.sqrt((((z - user_input[0]) / scale) ** 2).sum(axis=1))
country_table = country_table.assign(_dist=dist).sort_values("_dist")
top = country_table.head(10)[["country_ja", "year", "alcohol_l", "inactivity", "bmi",
                              "diabetes", "life_exp", "hale"]].round(1)
top.columns = ["国", "データ年", "飲酒 (L/年)", "運動不足率 %", "平均 BMI", "糖尿病 %",
               "実測 期待寿命", "実測 健康期待寿命"]
st.dataframe(top, width="stretch", hide_index=True)

# ---------- モデルの中身 ----------
with st.expander("🔍 モデルについて (特徴量重要度・評価結果)"):
    imp = bundle["feature_importances"]
    imp_df = pd.DataFrame({"特徴量": list(imp.keys()), "重要度": list(imp.values())})
    imp_df["特徴量"] = imp_df["特徴量"].map({
        "alcohol_l": "飲酒量", "inactivity": "運動不足率", "bmi": "平均 BMI", "diabetes": "糖尿病有病率"})
    st.bar_chart(imp_df.set_index("特徴量"))
    m = bundle["metrics"]["life_exp"]
    st.write(
        f"- 学習データ: {m['n_train']} 地域 (WHO GHO, 各国の最新年)\n"
        f"- 交差検証 MAE: **{m['cv_mae']:.2f} 年** (ベースライン平均値予測: {m['baseline_mae']:.2f} 年)\n"
        f"- 交差検証 R²: {m['cv_r2']:.2f}\n"
        f"- モデル: scikit-learn RandomForestRegressor (GridSearchCV 5-fold)"
    )
    st.scatter_chart(country_table.rename(columns={
        "inactivity": "運動不足率", "life_exp": "期待寿命"}).dropna(subset=["運動不足率", "期待寿命"]),
        x="運動不足率", y="期待寿命", height=300)

st.warning(
    "⚠️ このアプリは国レベルのデータから相関モデルを学習した**娯楽・学習用のシミュレーター**です。\n\n"
    "- 因果関係ではなく相関です（例：糖尿病率が高い国は高齢化が進んだ先進国が多く、"
    "「糖尿病が多い＝寿命が短い」という単純な関係にはならないことがあります）。\n"
    "- 学習データの範囲外（極端な値）は補正なしの外挿になるため、予測が直感と食い違うことがあります。\n"
    "- 個人の寿命を保証するものではなく、医学的な助言でもありません。"
)

with st.expander("📚 データ出典・ライセンス"):
    st.markdown(
        "- **データ**: World Health Organization, Global Health Observatory data repository "
        "(https://www.who.int/data/gho)。指標: 出生時期待寿命 (WHOSIS_000001), "
        "健康期待寿命 (WHOSIS_000002), 一人あたりアルコール消費 (SA_0000001688), "
        "身体活動不足率 (NCD_PAC), 成人平均 BMI (NCD_BMI_MEAN), 糖尿病有病率。"
        "WHO のデータ利用規約に従い出典を明記しています。\n"
        "- **モデル**: scikit-learn RandomForest を own code (train.py) で学習・評価。\n"
        "- 個人情報・業務データは含めていません。"
    )