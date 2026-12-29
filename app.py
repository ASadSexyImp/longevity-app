"""長寿予測アプリ — Streamlit フロントエンド (v3).

WHO GHO + World Bank の国別データで学習した RandomForest モデルの
決定木構造 (model/forests.npz) を読み込み、「国の環境 × 生活習慣シナリオ」
に対する期待寿命・健康期待寿命を予測する。

推論は sklearn ではなく**自前の numpy コード**で決定木を_walkして実行する。
pickle 形式のモデルファイルは sklearn / numpy のバージョン間に互換性保証が
なく、学習環境とデプロイ先 (Streamlit Cloud) のバージョンが異なると
読み込みに失敗するため、安定した数値配列形式 (NPZ) を使用する。

特徴量は「環境」(GDP・医療費 1人あたり) と「生活習慣・健康状態」
(飲酒・運動不足・BMI・肥満・高血圧・糖尿病) に分けている。
生活習慣だけでは富裕国バイアスが入るため、環境を併せて扱う。

実行: streamlit run app.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

MODEL_DIR = Path(__file__).resolve().parent / "model"

st.set_page_config(page_title="長寿予測アプリ", page_icon="🏃", layout="wide")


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


def forest_predict(prefix: str, x: np.ndarray) -> np.ndarray:
    """書き出した決定木を1本ずつ_walkし、木ごとの予測値を返す (純 numpy)."""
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
        while left[base + node] >= 0:  # 葉ノードまで分岐
            if x[feature[base + node]] <= threshold[base + node]:
                node = left[base + node]
            else:
                node = right[base + node]
        per_tree[i] = value[base + node]
    return per_tree


def predict_with_spread(prefix: str, x: np.ndarray) -> tuple[float, float, float]:
    """各決定木で予測し、中央値と 10-90 パーセンタイル帯を返す."""
    per_tree = forest_predict(prefix, x)
    return float(np.median(per_tree)), float(np.percentile(per_tree, 10)), float(np.percentile(per_tree, 90))


# ---------- サイドバー: 入力 ----------
st.sidebar.header("🎚️ シナリオ入力")

# プリセットは実データ (WHO + World Bank) の国別値に基づく
PRESETS = {
    "カスタム": None,
    "🇯🇵 日本 (実データ)": {"gdp_pc": 35548.0, "health_exp_pc": 4202.0, "alcohol_l": 6.26,
                             "inactivity": 50.57, "bmi": 21.8, "obesity": 5.90,
                             "raised_bp": 23.19, "diabetes": 11.24},
    "🇮🇹 イタリア (地中海型・実データ)": {"gdp_pc": 35657.0, "health_exp_pc": 3155.0, "alcohol_l": 8.44,
                             "inactivity": 49.37, "bmi": 25.6, "obesity": 13.99,
                             "raised_bp": 24.33, "diabetes": 9.09},
    "🛋️ 運動不足・肥満": {"gdp_pc": 45000.0, "health_exp_pc": 5000.0, "alcohol_l": 8.0,
                             "inactivity": 60.0, "bmi": 30.0, "obesity": 35.0,
                             "raised_bp": 40.0, "diabetes": 15.0},
    "🏃 マラソン走者並の生活 (日本の環境)": {"gdp_pc": 35548.0, "health_exp_pc": 4202.0, "alcohol_l": 4.0,
                             "inactivity": 5.0, "bmi": 22.0, "obesity": 5.0,
                             "raised_bp": 25.0, "diabetes": 4.0},
}

choice = st.sidebar.selectbox("プリセット", list(PRESETS.keys()))
defaults = PRESETS[choice] or {"gdp_pc": 20000.0, "health_exp_pc": 1000.0, "alcohol_l": 5.0,
                               "inactivity": 27.0, "bmi": 25.6, "obesity": 22.0,
                               "raised_bp": 32.0, "diabetes": 15.0}


def slider(label: str, key: str, min_v: float, max_v: float, step: float, help_text: str) -> float:
    return st.sidebar.slider(label, min_value=min_v, max_value=max_v,
                             value=float(defaults[key]), step=step, help=help_text)


st.sidebar.subheader("🏛️ 環境 (国レベル)")
gdp_pc = slider("💰 GDP 1人あたり (US$)", "gdp_pc", 500.0, 100000.0, 500.0,
                "国の経済水準。2022年の値。")
health_exp_pc = slider("🏥 医療費 1人あたり (US$)", "health_exp_pc", 20.0, 12000.0, 50.0,
                       "国の医療支出水準。2022年の値。")

st.sidebar.subheader("🍷 生活習慣・健康状態")
alcohol_l = slider("年間一人あたりアルコール消費量 (L)", "alcohol_l", 0.0, 25.0, 0.5,
                   "15歳以上の一人あたり純アルコール消費量。")
inactivity = slider("身体活動不足率 (%)", "inactivity", 0.0, 80.0, 1.0,
                    "成人18歳以上で推奨される身体活動量に届いていない人の割合。")
bmi = slider("平均 BMI (kg/m²)", "bmi", 18.0, 40.0, 0.5,
             "体格指標。25以上で過体重、30以上で肥満。")
obesity = slider("肥満率 (%)", "obesity", 0.0, 60.0, 0.5,
                 "BMI>=30 の成人の割合（年齢標準化）。")
raised_bp = slider("高血圧率 (%)", "raised_bp", 10.0, 50.0, 0.5,
                   "収縮期血圧>=140 または拡張期>=90 の割合（年齢標準化）。")
diabetes = slider("糖尿病有病率 (%)", "diabetes", 0.0, 40.0, 0.5,
                  "糖尿病の有病率（crude）。健康状態の指標であり、生活習慣の直接の操作変数ではない。")

# モデルの特徴量順 (FEATURES) に並べ替えて構築
user_input = np.array([[{"alcohol_l": alcohol_l, "inactivity": inactivity, "bmi": bmi,
                         "diabetes": diabetes, "obesity": obesity, "raised_bp": raised_bp,
                         "gdp_pc": gdp_pc, "health_exp_pc": health_exp_pc}[f] for f in FEATURES]])


# ---------- 予測 ----------
life_pred, life_lo, life_hi = predict_with_spread("life_exp", user_input[0])
hale_pred, hale_lo, hale_hi = predict_with_spread("hale", user_input[0])

# ---------- メイン画面 ----------
st.title("🏃 長寿予測アプリ")
st.caption(
    "国の環境 (GDP・医療費) と生活習慣・健康状態のシナリオから、"
    "WHO + World Bank の国別データで学習したモデルが"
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
st.subheader("🌍 近い環境・生活習慣の国々は?")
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
show_cols = ["country_ja", "year", "alcohol_l", "inactivity", "bmi", "obesity",
             "raised_bp", "diabetes", "gdp_pc", "health_exp_pc", "life_exp", "hale"]
top = z.head(10)[show_cols].round(1)
top.columns = ["国", "データ年", "飲酒 (L/年)", "運動不足率 %", "平均 BMI", "肥満率 %",
               "高血圧率 %", "糖尿病 %", "GDP (US$)", "医療費 (US$)",
               "実測 期待寿命", "実測 健康期待寿命"]
st.dataframe(top, width="stretch", hide_index=True)

# ---------- モデルの中身 ----------
with st.expander("🔍 モデルについて (特徴量重要度・評価結果)"):
    ja = {"alcohol_l": "飲酒量", "inactivity": "運動不足率", "bmi": "平均 BMI",
          "diabetes": "糖尿病有病率", "obesity": "肥満率", "raised_bp": "高血圧率",
          "gdp_pc": "GDP 1人あたり", "health_exp_pc": "医療費 1人あたり"}
    for target, label in [("life_exp", "期待寿命モデル"), ("hale", "健康期待寿命モデル")]:
        imp = meta["feature_importances"][target]
        imp_df = pd.DataFrame({"特徴量": [ja.get(k, k) for k in imp], "重要度": list(imp.values())})
        st.markdown(f"**{label}**")
        st.bar_chart(imp_df.set_index("特徴量"))
    for target in ["life_exp", "hale"]:
        m = meta["metrics"][target]
        st.write(
            f"- {target}: 学習データ {m['n_train']} 地域 / "
            f"交差検証 MAE: **{m['cv_mae']:.2f} 年** (ベースライン: {m['baseline_mae']:.2f} 年) / "
            f"R²: {m['cv_r2']:.2f} / params: {m['best_params']}"
        )
    st.write("モデル: scikit-learn RandomForestRegressor (GridSearchCV 5-fold) で学習。"
             "推論は sklearn に依存しない自前 numpy 実装 (forests.npz の決定木構造を Walking)。")
    st.scatter_chart(country_table.rename(columns={
        "inactivity": "運動不足率", "life_exp": "期待寿命"}).dropna(subset=["運動不足率", "期待寿命"]),
        x="運動不足率", y="期待寿命", height=300)

st.warning(
    "⚠️ このアプリは国レベルのデータから相関モデルを学習した**シミュレーター**です。\n\n"
    "- 生活習慣指標だけでは、富裕な国ほど飲酒量・BMI・運動不足率が高い傾向があり、"
    "寿命との相関が逆転します（生態学的誤謬）。そのため環境指標 (GDP・医療費) を併せて扱います。\n"
    "- 因果関係ではなく相関です。学習データの範囲外の値は外挿になります。\n"
    "- 個人の寿命を保証するものではなく、医学的な助言でもありません。"
)

with st.expander("📚 データ出典・ライセンス"):
    st.markdown(
        "- **データ**: World Health Organization, Global Health Observatory "
        "(https://www.who.int/data/gho) — 期待寿命・健康期待寿命・飲酒・身体活動不足率・"
        "平均BMI・肥満率・高血圧率・糖尿病有病率。\n"
        "- **環境指標**: World Bank Open Data (2022年) — GDP 1人あたり、医療費 1人あたり。\n"
        "- **モデル**: scikit-learn RandomForest を自分のコード (train.py) で学習・評価。\n"
        "- 個人情報・業務データは含めていません。"
    )
