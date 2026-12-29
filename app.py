"""長寿予測アプリ.

models/model.py で学習・評価したモデルの決定木構造を models/forests.npz に
書き出して読み込み、純粋な numpy のコードで木をたどって予測を実行する。

pickle ファイルのまま使用しないのは、sklearn / numpy のバージョン間に
互換性保証がなく、学習環境とデプロイ先 (Streamlit Cloud) のバージョンが
異なると読み込みに失敗しやすいため。

データ: World Health Organization (GHO) と World Bank Open Data
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

MODEL_DIR = Path(__file__).resolve().parent / "models"

st.set_page_config(page_title="長寿予測アプリ", page_icon="🌱", layout="centered")

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Zen+Kaku+Gothic+New:wght@400;500;700;900&family=Barlow+Condensed:wght@500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Zen Kaku Gothic New', sans-serif;
}

.hero {
    padding-bottom: 0.9rem;
    margin-bottom: 1.3rem;
    border-bottom: 3px solid #0e7a5c;
}
.hero-title {
    font-size: 2rem;
    font-weight: 900;
    letter-spacing: -0.02em;
    color: #17332b;
}
.hero-sub {
    font-size: 0.9rem;
    color: #5c6b66;
    line-height: 1.7;
    margin-top: 0.3rem;
}

.result-card {
    background: #17332b;
    border-radius: 16px;
    padding: 1.3rem 1.5rem 1.1rem;
    margin-bottom: 0.5rem;
}
.result-label {
    font-size: 0.78rem;
    font-weight: 500;
    letter-spacing: 0.1em;
    color: #8fb3a7;
}
.result-value {
    font-family: 'Barlow Condensed', sans-serif;
    font-size: 3.2rem;
    font-weight: 700;
    line-height: 1.15;
    color: #ffffff;
}
.result-value small {
    font-size: 1.3rem;
    font-weight: 500;
    color: #8fb3a7;
}
.result-meta {
    font-size: 0.8rem;
    color: #b9cdc6;
    border-top: 1px solid #2b4a40;
    padding-top: 0.6rem;
    margin-top: 0.3rem;
}
.result-meta b {
    color: #7fd6b4;
    font-weight: 700;
}

.section-title {
    font-size: 1.1rem;
    font-weight: 700;
    color: #17332b;
    margin: 1.6rem 0 0.6rem;
}
</style>
"""

st.markdown(CSS, unsafe_allow_html=True)


@st.cache_resource
def load_model():
    npz = np.load(MODEL_DIR / "forests.npz")
    arrays = {k: npz[k] for k in npz.files}
    meta = json.loads((MODEL_DIR / "metadata.json").read_text(encoding="utf-8"))
    return arrays, meta


arrays, meta = load_model()
FEATURES: list[str] = meta["features"]
country_table = pd.DataFrame(meta["country_table"])
LOG_FEATURES = {"gdp_pc", "health_exp_pc"}

# 実データ (WHO + World Bank) に合わせた、よく使うシナリオ
PRESETS = {
    "カスタム": None,
    "日本": {"gdp_pc": 35548.0, "health_exp_pc": 4202.0, "alcohol_l": 6.26,
            "inactivity": 50.57, "bmi": 21.8, "obesity": 5.90,
            "raised_bp": 23.19, "diabetes": 11.24},
    "イタリア": {"gdp_pc": 35657.0, "health_exp_pc": 3155.0, "alcohol_l": 8.44,
               "inactivity": 49.37, "bmi": 25.6, "obesity": 13.99,
               "raised_bp": 24.33, "diabetes": 9.09},
    "運動不足・肥満寄り": {"gdp_pc": 45000.0, "health_exp_pc": 5000.0, "alcohol_l": 8.0,
                     "inactivity": 60.0, "bmi": 30.0, "obesity": 35.0,
                     "raised_bp": 40.0, "diabetes": 15.0},
    "very活発な生活": {"gdp_pc": 35548.0, "health_exp_pc": 4202.0, "alcohol_l": 4.0,
                 "inactivity": 5.0, "bmi": 22.0, "obesity": 5.0,
                 "raised_bp": 25.0, "diabetes": 4.0},
}

st.sidebar.header("シナリオ入力")
choice = st.sidebar.selectbox("プリセット (生活習慣から読み込む)", list(PRESETS.keys()))
defaults = PRESETS[choice] or {"gdp_pc": 20000.0, "health_exp_pc": 1000.0, "alcohol_l": 5.0,
                               "inactivity": 27.0, "bmi": 25.6, "obesity": 22.0,
                               "raised_bp": 32.0, "diabetes": 15.0}


def slider(label: str, key: str, min_v: float, max_v: float, step: float) -> float:
    return st.sidebar.slider(label, min_value=min_v, max_value=max_v,
                             value=float(defaults[key]), step=step)


st.sidebar.markdown("**国の環境**")
gdp_pc = slider("GDP 1人あたり (US$)", "gdp_pc", 500.0, 100000.0, 500.0)
health_exp_pc = slider("医療費 1人あたり (US$)", "health_exp_pc", 20.0, 12000.0, 50.0)

st.sidebar.markdown("**生活習慣・健康状態**")
alcohol_l = slider("アルコール消費量 (L/年)", "alcohol_l", 0.0, 25.0, 0.5)
inactivity = slider("身体活動不足率 (%)", "inactivity", 0.0, 80.0, 1.0)
bmi = slider("平均 BMI", "bmi", 18.0, 40.0, 0.5)
obesity = slider("肥満率 (%)", "obesity", 0.0, 60.0, 0.5)
raised_bp = slider("高血圧率 (%)", "raised_bp", 10.0, 50.0, 0.5)
diabetes = slider("糖尿病有病率 (%)", "diabetes", 0.0, 40.0, 0.5)

# モデルの特徴量順 (FEATURES) に並べる
user_input = np.array([[{"alcohol_l": alcohol_l, "inactivity": inactivity, "bmi": bmi,
                         "diabetes": diabetes, "obesity": obesity, "raised_bp": raised_bp,
                         "gdp_pc": gdp_pc, "health_exp_pc": health_exp_pc}[f] for f in FEATURES]])


def predict(prefix: str, x: np.ndarray) -> tuple[float, float, float]:
    """決定木を 1 本ずつ純 numpy でたどった予測値から、中央値と 10-90% の帯を返す."""
    feature = arrays[f"{prefix}__feature"]
    threshold = arrays[f"{prefix}__threshold"]
    left = arrays[f"{prefix}__left"]
    right = arrays[f"{prefix}__right"]
    value = arrays[f"{prefix}__value"]
    tree_start = arrays[f"{prefix}__tree_start"]

    per_tree = np.empty(len(tree_start))
    for i in range(len(tree_start)):
        base = tree_start[i]
        node = 0
        while left[base + node] >= 0:  # 葉ノードまで分岐する
            if x[feature[base + node]] <= threshold[base + node]:
                node = left[base + node]
            else:
                node = right[base + node]
        per_tree[i] = value[base + node]
    return (float(np.median(per_tree)),
            float(np.percentile(per_tree, 10)),
            float(np.percentile(per_tree, 90)))


life_pred, life_lo, life_hi = predict("life_exp", user_input[0])
hale_pred, hale_lo, hale_hi = predict("hale", user_input[0])

# ---------- メイン画面 ----------
st.markdown(
    '<div class="hero">'
    '<div class="hero-title">長寿予測</div>'
    '<div class="hero-sub">'
    "国の環境 (GDP・医療費) と生活習慣・健康状態を変えると、"
    "モデルが「期待寿命」と「健康期待寿命」を予測します。"
    "WHO と World Bank が公開している 約190の地域分のデータで学習済みです。"
    "</div></div>",
    unsafe_allow_html=True,
)

c1, c2 = st.columns(2)
with c1:
    st.markdown(
        '<div class="result-card">'
        '<div class="result-label">予測 期待寿命</div>'
        f'<div class="result-value">{life_pred:.1f}<small>歳</small></div>'
        '<div class="result-meta">予測のばらつき <b>'
        f'{life_lo:.1f} – {life_hi:.1f}</b> 歳</div></div>',
        unsafe_allow_html=True,
    )
with c2:
    st.markdown(
        '<div class="result-card">'
        '<div class="result-label">予測 健康期待寿命</div>'
        f'<div class="result-value">{hale_pred:.1f}<small>歳</small></div>'
        '<div class="result-meta">予測のばらつき <b>'
        f'{hale_lo:.1f} – {hale_hi:.1f}</b> 歳</div></div>',
        unsafe_allow_html=True,
    )
st.caption("※ 「予測のばらつき」はモデルの木ごとの言い分の幅 (10–90%) で、寿命そのものの範囲ではありません。")

# ---------- 近い条件の国 ----------
st.markdown('<div class="section-title">同じような条件の国は、実際にどんな寿命?</div>',
            unsafe_allow_html=True)
z = country_table.copy()
for col in LOG_FEATURES:
    if col in z:
        z[col] = np.log1p(z[col])
scale = z[FEATURES].std(axis=0) + 1e-9
u = user_input[0].copy().astype(float)
for j, f in enumerate(FEATURES):
    if f in LOG_FEATURES:
        u[j] = np.log1p(u[j])
dist = np.sqrt((((z[FEATURES].to_numpy() - u) / scale.to_numpy()) ** 2).sum(axis=1))
z = z.assign(_dist=dist).sort_values("_dist")
show_cols = ["country_ja", "year", "life_exp", "hale"]
top = z.head(5)[show_cols].round(1)
top.columns = ["国", "データ年", "期待寿命 (実測)", "健康期待寿命 (実測)"]
st.dataframe(top, hide_index=True, width="stretch")
st.caption("※ 表の値は実際のデータ (WHO) からの集計です。")

# ---------- モデルについて ----------
with st.expander("この予測はどのように作られている？ (モデルと評価)"):
    st.markdown(
        "scikit-learn の RandomForestRegressor を使っています。"
        "たくさんの決定木を作り、それぞれに予測をさせて、その中央値を返す方式です。"
    )
    ja = {"alcohol_l": "アルコール消費量", "inactivity": "身体活動不足率", "bmi": "平均 BMI",
          "diabetes": "糖尿病有病率", "obesity": "肥満率", "raised_bp": "高血圧率",
          "gdp_pc": "GDP 1人あたり", "health_exp_pc": "医療費 1人あたり"}
    st.markdown("**どう評価したか**")
    st.markdown(
        "5-fold の交差検証を使いました。データを5つに分け、4つで学習して残りの1つで試す、"
        "というのを5回行い、その時の誤差 (MAE: 平均して何年ずれるか) を平均しています。"
    )
    m1 = meta["metrics"]["life_exp"]
    m2 = meta["metrics"]["hale"]
    st.table(pd.DataFrame({
        "モデル": ["期待寿命", "健康期待寿命"],
        "MAE": [f"約 {m1['cv_mae']:.1f} 年", f"約 {m2['cv_mae']:.1f} 年"],
        "ベースライン (平均を返すだけ)": [f"約 {m1['baseline_mae']:.1f} 年",
                                f"約 {m2['baseline_mae']:.1f} 年"],
    }))
    st.caption(
        "生活習慣だけだと、金持ちな国ほど飲酒量や BMI が高かったりして、"
        "寿命との関係が逆に見えてしまうことがある。"
        "そのため国の環境 (GDP・医療費) も特徴として加えています。"
    )

    for target, label in [("life_exp", "期待寿命"), ("hale", "健康期待寿命")]:
        st.markdown(f"**{label}で重要だった項目**")
        imp = meta["feature_importances"][target]
        imp_df = pd.DataFrame({"特徴": [ja.get(k, k) for k in imp], "重要度": [imp[k] for k in imp]})
        st.bar_chart(imp_df.set_index("特徴"))

    chart = country_table.rename(columns={"inactivity": "身体活動不足率", "life_exp": "期待寿命"})
    st.scatter_chart(chart, x="身体活動不足率", y="期待寿命", height=300)

# ---------- データとライセンス ----------
with st.expander("データとライセンス"):
    st.markdown(
        "- データ: World Health Organization, Global Health Observatory "
        "(https://www.who.int/data/gho) — 期待寿命・健康期待寿命・飲酒・身体活動不足率・"
        "平均 BMI・肥満率・高血圧率・糖尿病有病率。\n"
        "- 環境指標: World Bank Open Data — GDP 1人あたり、医療費 1人あたり。\n"
        "- このアプリは国のレベルのデータの相関から予測するシミュレータで、"
        "個人の寿命を保証するものでも、医学的な助言でもありません。"
    )