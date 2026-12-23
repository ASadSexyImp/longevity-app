"""WHO Global Health Observatory (GHO) API から国別ヘルスデータを取得するスクリプト.

対象指標:
  - WHOSIS_000001  Life expectancy at birth (years)          ← 予測ターゲット
  - WHOSIS_000002  Healthy life expectancy (HALE) at birth     ← 副次ターゲット
  - SA_0000001688  Alcohol, total per capita (15+) consumption (L)
  - NCD_PAC         Insufficient physical activity, adults 18+ (%)
  - NCD_BMI_MEAN    Mean BMI among adults (age-standardized)
  - NCD_DIABETES_PREVALENCE_CRUDE  Diabetes prevalence, crude (%)
  - NCD_BMI_30A     Obesity among adults, BMI>=30 (age-standardized, %)
  - BP_04           Raised blood pressure (age-standardized, %)

  交絡因子 (World Bank Open Data, 2022年):
  - NY.GDP.PCAP.CD  GDP per capita (current US$)
  - SH.XPD.CHEX.PC.CD  Current health expenditure per capita (current US$)

データ出典:
  - World Health Organization, Global Health Observatory data repository
    (https://www.who.int/data/gho) — WHO データ利用規約に従い出典を明記

出力: data/country_dataset.csv  (国 × 指標、最新年ベース)

注意: GHO API は 1 クエリあたり 1000 行まで。TimeDim をチャンク分割して全件取得する。
"""
from __future__ import annotations

import csv
import json
import sys
import time
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "data"))

API_BASE = "https://ghoapi.azureedge.net/api"
OUT_DIR = Path(__file__).resolve().parent.parent / "data"
YEAR_CHUNK = 4  # 1 クエリの年幅（1000 行上限を避けるため分割）
YEAR_START = 2000
YEAR_END = 2026

# 指標コード -> (CSV列名, 日本語ラベル, 性別维度フィルタ or None)
INDICATORS = {
    "WHOSIS_000001": ("life_exp", "Life expectancy at birth (years)", "SEX_BTSX"),
    "WHOSIS_000002": ("hale", "Healthy life expectancy at birth (years)", "SEX_BTSX"),
    "SA_0000001688": ("alcohol_l", "Alcohol per capita consumption (L, 15+)", None),
    "NCD_PAC": ("inactivity", "Insufficient physical activity, adults (%)", None),
    "NCD_BMI_MEAN": ("bmi", "Mean BMI among adults (kg/m2)", None),
    "NCD_DIABETES_PREVALENCE_CRUDE": ("diabetes", "Diabetes prevalence, crude (%)", None),
    "NCD_BMI_30A": ("obesity", "Obesity among adults, BMI>=30 (age-standardized) (%)", "SEX_BTSX"),
    "BP_04": ("raised_bp", "Raised blood pressure (age-standardized) (%)", "SEX_BTSX"),
}

# World Bank: iso3 -> {col: value} (2022年)
WORLD_BANK = {
    "NY.GDP.PCAP.CD": "gdp_pc",
    "SH.XPD.CHEX.PC.CD": "health_exp_pc",
}


def fetch_world_bank() -> dict[str, dict[str, float]]:
    """World Bank Open Data API から 2022年のGDP・医療費 1人あたりを取得する。"""
    out: dict[str, dict[str, float]] = defaultdict(dict)
    for ind, col in WORLD_BANK.items():
        url = (f"https://api.worldbank.org/v2/country/all/indicator/{ind}"
               f"?format=json&date=2022&per_page=20000")
        data = _get_json(url)
        for row in data[1] if len(data) > 1 else []:
            if row.get("countryiso3code") and row.get("value") is not None:
                out[row["countryiso3code"]][col] = float(row["value"])
        print(f"  world bank {ind}: {len(data[1]) if len(data) > 1 else 0} rows")
        time.sleep(1)
    return out


def _get_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    last_exc: Exception | None = None
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                return json.load(resp)
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            wait = 2 ** attempt * 5
            print(f"  retry after error ({exc!r}), wait {wait}s")
            time.sleep(wait)
    raise RuntimeError(f"failed to fetch {url}") from last_exc


def fetch_all(code: str, dim1: str | None) -> list[dict]:
    """TimeDim をチャンク分割して全取得する（API は 1000 行上限・nextLink なし）."""
    rows: list[dict] = []
    seen: set[tuple] = set()
    for y0 in range(YEAR_START, YEAR_END, YEAR_CHUNK):
        y1 = min(y0 + YEAR_CHUNK - 1, YEAR_END - 1)
        params = {"$select": "SpatialDim,Dim1,TimeDim,NumericValue", "$top": "1000"}
        filt = f"TimeDim ge {y0} and TimeDim le {y1}"
        if dim1 is not None:
            filt = f"Dim1 eq '{dim1}' and {filt}"
        params["$filter"] = filt
        url = f"{API_BASE}/{code}?{urllib.parse.urlencode(params)}"
        data = _get_json(url)
        chunk = data.get("value", [])
        if len(chunk) >= 1000:
            print(f"  WARNING: {code} chunk {y0}-{y1} may be truncated (1000 rows)")
        for r in chunk:
            key = (r["SpatialDim"], str(r.get("Dim1")), r.get("TimeDim"))
            if key not in seen:
                seen.add(key)
                rows.append(r)
        time.sleep(0.3)
    return rows


def fetch_country_names() -> dict[str, str]:
    """ISO3 -> 日本語名（静的マップ）を返す."""
    from country_names import COUNTRY_JA  # data/ 以下のモジュール
    return dict(COUNTRY_JA)


def main() -> None:
    # country -> col -> {year: value}
    table: dict[str, dict[str, dict[int, float]]] = defaultdict(dict)
    names = fetch_country_names()

    for code, (col, _label, dim1) in INDICATORS.items():
        print(f"fetching {code} ...")
        rows = fetch_all(code, dim1)
        print(f"  rows={len(rows)} countries={len(set(r['SpatialDim'] for r in rows))}")
        for r in rows:
            country = r["SpatialDim"]
            val = r.get("NumericValue")
            year = r.get("TimeDim")
            if val is None or year is None:
                continue
            table[country].setdefault(col, {})[int(year)] = float(val)
        time.sleep(1)

    print("fetching World Bank indicators ...")
    wb = fetch_world_bank()

    OUT_DIR.mkdir(exist_ok=True)
    out_path = OUT_DIR / "country_dataset.csv"
    wb_cols = list(WORLD_BANK.values())
    cols = ["iso3", "country", "year"] + [v[0] for v in INDICATORS.values()] + wb_cols
    with out_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for iso3 in sorted(table):
            by_col = table[iso3]
            row = {"iso3": iso3, "country": names.get(iso3, iso3), "year": ""}
            for code, (col, _label, _d) in INDICATORS.items():
                yrs = by_col.get(col, {})
                if yrs:
                    latest = max(yrs)
                    row[col] = yrs[latest]
                    row["year"] = latest
            for col in wb_cols:
                if col in wb.get(iso3, {}):
                    row[col] = wb[iso3][col]
            writer.writerow(row)
    print(f"wrote {out_path} ({len(table)} countries)")


if __name__ == "__main__":
    main()