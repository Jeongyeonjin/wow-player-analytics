# -*- coding: utf-8 -*-
"""
STEP 3c. 종족별 업데이트 효과 (보정 후) — 전체 종족과 안정 3종족 결과가 왜 다른지 확인

질문: 보정 후 전체 종족(리치왕 +72%)과 안정 3종족(+55%)이 다르다. 남은 수집 문제인가, 종족마다 반응이 달랐나?
방법: step3와 같은 주 모델(패턴+추세 8주)로 종족별 효과(업데이트 후 1~2주 합산)와 가짜 업데이트일 90% 범위를 구한다.
      언데드는 수집 실패가 없던 종족이라, 언데드도 안정 3종족보다 크게 반응했다면 '종족마다 반응이 다름'의 근거가 된다.
입력: step3/hourly_ccu_by_race.csv, step3/hourly_ccu_fixed.csv
출력: step3/effect_by_race.csv
실행: python step3c_race_effects.py
"""
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import ccu_models as M

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
OUT = HERE / "step3"
H = pd.read_csv(OUT / "hourly_ccu_by_race.csv", parse_dates=["hour"], index_col="hour")
FX = pd.read_csv(OUT / "hourly_ccu_fixed.csv", parse_dates=["hour"], index_col="hour")
H = H.join(FX[["rounds_kept", "all_fixed", "BloodElf_fixed", "stable3_fixed"]])
CHUNJIE = [(pd.Timestamp("2008-02-06"), pd.Timestamp("2008-02-12"))]
EVENTS = {"2.4.0": (pd.Timestamp("2008-03-27"), None),
          "3.0.2": (pd.Timestamp("2008-10-23"), pd.Timestamp("2008-11-18")),
          "WotLK": (pd.Timestamp("2008-11-18"), None)}
PLACEBO = pd.date_range("2008-04-24", "2008-09-25", freq="7D")


def series(col):
    ok = H["rounds"] >= 3
    if col.endswith("_fixed"):
        ok &= H["rounds_kept"] >= 2
    return H[col].where(ok)


def effect_w12(y, origin, end=None):
    fut = pd.date_range(origin, periods=M.HORIZON, freq="h")
    pred = pd.Series(np.exp(M.trend_profile(np.log(y.loc[:origin - pd.Timedelta(hours=1)]), fut, 8, CHUNJIE)), index=fut)
    act = y.reindex(fut)
    ok = act.notna() & pred.notna() & (np.arange(M.HORIZON) // M.WEEK <= 1)
    if end is not None:
        ok &= fut < end
    return (act[ok].mean() / pred[ok].mean() - 1) * 100 if ok.sum() >= 100 else np.nan


rows = []
for col, name in [("BloodElf_fixed", "블러드엘프(보정)"), ("Undead", "언데드"), ("Orc", "오크"), ("Tauren", "타우렌"),
                  ("Troll", "트롤"), ("stable3", "안정 3종족"), ("all_fixed", "전체(보정)")]:
    y = series(col)
    band = np.nanquantile(np.abs([effect_w12(y, o) for o in PLACEBO]), .9)
    rows.append({"종족": name, **{ev: round(effect_w12(y, *v), 1) for ev, v in EVENTS.items()}, "가짜 90% 범위(±%)": round(band, 1)})
T = pd.DataFrame(rows)
print("## 종족별 업데이트 효과 (패턴+추세 8주, 업데이트 후 1~2주 합산 %)")
print(T.to_string(index=False))
T.to_csv(OUT / "effect_by_race.csv", index=False, encoding="utf-8-sig")
