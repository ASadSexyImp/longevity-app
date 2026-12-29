"""長寿予測モデルの学習・評価・エクスポートスクリプト.

データ: data/country_dataset.csv (scripts/fetch_data.py で生成)
  - 出典: World Health Organization (WHO) Global Health Observatory
    https://www.who.int/data/gho  (国別・最新年、約 190 地域)
  - 環境指標: World Bank Open Data (GDP・医療費 1人あたり)

モデル: scikit-learn RandomForestRegressor
  - GridSearchCV (5-fold KFold, neg_mean_absolute_error) で最適化
  - 予測ターゲット: life_exp (出生時期待寿命) / hale (健康期待寿命)
  - 特徴量:
      生活習慣・健康状態: alcohol_l, inactivity, bmi, obesity, raised_bp, diabetes
      環境 (交絡因子): gdp_pc, health_exp_pc
    ※ 生活習慣だけでは富裕国バイアスが入るため、環境指標を併せて扱う。

評価: 5-fold 交差検証の cross_val_predict による MAE / R² と、
  「平均値予測」ベースラインとの差を表示する。

書き出し:
  models/forests.npz     決定木構造 (feature / threshold / left / right / value / tree_start)
  models/metadata.json   特徴量名・国別データ・評価指標

  sklearn の pickle (joblib) は sklearn / numpy のバージョン間に互換性保証が
  なく、学習環境とデプロイ先 (Streamlit Cloud) のバージョンが異なると
  読み込みに失敗する。そのため、決定木構造だけを安定した数値配列形式
  (NPZ) に書き出し、アプリ側では sklearn を使わず純粋な numpy コードで
  推論 (決定木を walk) を実行する。

実行: python models/model.py   (リポジトリ直下から)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, GridSearchCV, cross_val_predict

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "country_dataset.csv"
MODEL_DIR = Path(__file__).resolve().parent  # models/

sys.path.insert(0, str(ROOT / "data"))
from country_names import ja_name  # noqa: E402

# 生活習慣・健康状態 (ユーザーがスライダーで操作する指標)
LIFESTYLE_FEATURES = ["alcohol_l", "inactivity", "bmi", "obesity", "raised_bp", "diabetes"]
# 環境 (国レベルの交絡因子。生活習慣だけでは富裕国バイアスが入るため併せて扱う)
ENV_FEATURES = ["gdp_pc", "health_exp_pc"]
FEATURES = LIFESTYLE_FEATURES + ENV_FEATURES
TARGETS = ["life_exp", "hale"]

PARAM_GRID = {
    "n_estimators": [200, 400],
    "max_depth": [6, 10, None],
    "min_samples_leaf": [1, 2, 4],
}


def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df = df.dropna(subset=["life_exp"])
    df = df.dropna(subset=FEATURES)
    df["country_ja"] = df["iso3"].map(ja_name)
    return df


def train_target(df: pd.DataFrame, target: str) -> tuple[object, dict]:
    X = df[FEATURES].to_numpy()
    y = df[target].to_numpy()
    grid = GridSearchCV(
        RandomForestRegressor(random_state=42, n_jobs=-1),
        PARAM_GRID,
        scoring="neg_mean_absolute_error",
        cv=KFold(n_splits=5, shuffle=True, random_state=42),
        n_jobs=-1,
    )
    grid.fit(X, y)
    best = grid.best_estimator_

    # 5-fold 交差検証による一般化性能（交差予測ベース）
    pred = cross_val_predict(best, X, y, cv=KFold(n_splits=5, shuffle=True, random_state=42))
    metrics = {
        "cv_mae": float(mean_absolute_error(y, pred)),
        "cv_r2": float(r2_score(y, pred)),
        "best_params": grid.best_params_,
        "n_train": int(len(df)),
    }

    # ベースライン（平均値予測）との比較
    dummy_pred = np.full_like(y, y.mean(), dtype=float)
    metrics["baseline_mae"] = float(mean_absolute_error(y, dummy_pred))
    return best, metrics


def export_forest(model, prefix: str, store: dict) -> None:
    """RandomForest の各決定木を平たんな配列に連結して store に追加する."""
    feats, thrs, lefts, rights, vals = [], [], [], [], []
    starts = []
    pos = 0
    for est in model.estimators_:
        t = est.tree_
        n = t.node_count
        starts.append(pos)
        feats.append(t.feature.astype(np.int32))
        thrs.append(t.threshold.astype(np.float64))
        lefts.append(t.children_left.astype(np.int32))
        rights.append(t.children_right.astype(np.int32))
        vals.append(t.value[:, 0, 0].astype(np.float64))
        pos += n
    store[f"{prefix}__feature"] = np.concatenate(feats)
    store[f"{prefix}__threshold"] = np.concatenate(thrs)
    store[f"{prefix}__left"] = np.concatenate(lefts)
    store[f"{prefix}__right"] = np.concatenate(rights)
    store[f"{prefix}__value"] = np.concatenate(vals)
    store[f"{prefix}__tree_start"] = np.array(starts, dtype=np.int64)


def main() -> None:
    df = load_data()
    print(f"training rows: {len(df)}, countries: {df['iso3'].nunique()}")

    models: dict = {}
    all_metrics: dict = {}
    for target in TARGETS:
        print(f"\n=== training model for {target} ===")
        model, metrics = train_target(df, target)
        print(f"best params: {metrics['best_params']}")
        print(f"CV MAE: {metrics['cv_mae']:.2f} 年  (baseline MAE: {metrics['baseline_mae']:.2f} 年)")
        print(f"CV R2 : {metrics['cv_r2']:.3f}")
        models[target] = model
        all_metrics[target] = metrics

    importances = {
        target: dict(zip(FEATURES, models[target].feature_importances_.round(4)))
        for target in TARGETS
    }
    print("\nfeature importances:", importances)

    # --- 書き出し (バージョン非依存の NPZ + metadata.json) ---
    store: dict[str, np.ndarray] = {}
    for target in TARGETS:
        export_forest(models[target], target, store)
    np.savez_compressed(MODEL_DIR / "forests.npz", **store)

    meta = {
        "features": FEATURES,
        "targets": TARGETS,
        "metrics": all_metrics,
        "feature_importances": importances,
        "country_table": df[["iso3", "country_ja", "year", *FEATURES, *TARGETS]].to_dict(orient="records"),
        "trained_on": pd.Timestamp.now(tz="Asia/Tokyo").isoformat(),
    }
    (MODEL_DIR / "metadata.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    for f in ["forests.npz", "metadata.json"]:
        p = MODEL_DIR / f
        print(f"wrote {p} ({p.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    sys.exit(main())
