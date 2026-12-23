"""長寿予測モデルの学習・評価スクリプト.

データ: data/country_dataset.csv (scripts/fetch_data.py で生成)
  - 出典: World Health Organization (WHO) Global Health Observatory
    https://www.who.int/data/gho  (国別・最新年、約 190 地域)

モデル: scikit-learn RandomForestRegressor
  - GridSearchCV (5-fold) でハイパーパラメータ最適化
  - 予測ターゲット:
      life_exp : 出生時の期待寿命 (WHOSIS_000001)
      hale     : 健康期待寿命 (WHOSIS_000002)
  - 特徴量:
      生活習慣・健康状態: alcohol_l (飲酒 L), inactivity (身体活動不足率 %),
        bmi (平均 BMI), obesity (肥満率 %), raised_bp (高血圧率 %),
        diabetes (糖尿病有病率 %)
      環境 (交絡因子): gdp_pc (GDP 1人あたり US$), health_exp_pc (医療費 1人あたり US$)
    ※ 生活習慣だけでは富裕国バイアスが入るため、環境指標を併せて扱う。

出力: model/bundle.joblib  (推論に使うモデル一式 + 評価結果 + 比較用データ)

実行: python train.py   (リポジトリ直下から)
"""
from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "country_dataset.csv"
MODEL_DIR = ROOT / "model"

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
    from sklearn.model_selection import cross_val_predict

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


def main() -> None:
    df = load_data()
    print(f"training rows: {len(df)}, countries: {df['iso3'].nunique()}")
    print(df[FEATURES + TARGETS].describe().round(2).to_string())

    models: dict[str, object] = {}
    all_metrics: dict[str, dict] = {}
    for target in TARGETS:
        print(f"\n=== training model for {target} ===")
        model, metrics = train_target(df, target)
        print(f"best params: {metrics['best_params']}")
        print(f"CV MAE: {metrics['cv_mae']:.2f} 年  (baseline MAE: {metrics['baseline_mae']:.2f} 年)")
        print(f"CV R2 : {metrics['cv_r2']:.3f}")
        models[target] = model
        all_metrics[target] = metrics

    # 特徴量重要度（両モデル）
    importances = {
        target: dict(zip(FEATURES, models[target].feature_importances_.round(4)))
        for target in TARGETS
    }
    print("\nfeature importances:", importances)

    MODEL_DIR.mkdir(exist_ok=True)
    bundle = {
        "features": FEATURES,
        "targets": TARGETS,
        "models": models,
        "metrics": all_metrics,
        "feature_importances": importances,
        "feature_groups": {"lifestyle": LIFESTYLE_FEATURES, "environment": ENV_FEATURES},
        "country_table": df[
            ["iso3", "country_ja", "year", *FEATURES, *TARGETS]
        ].to_dict(orient="records"),
        "trained_on": pd.Timestamp.now(tz="Asia/Tokyo").isoformat(),
    }
    out = MODEL_DIR / "bundle.joblib"
    joblib.dump(bundle, out, compress=3)
    print(f"\nsaved {out} ({out.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()