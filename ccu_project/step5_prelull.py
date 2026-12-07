# -*- coding: utf-8 -*-
"""
STEP 5. 공백기(2008-10-02~) 이전 기준 재추정

step3는 업데이트 직전 8주로 '없었다면'을 만들었다. 그런데 10월 초부터 접속자가 한 단계 꺼진 공백기가 있어서,
리치왕(11/18) 직전 8주는 대부분 공백기라 기준선이 낮고 효과가 부풀 수 있다.
여기서는 공백기 시작 직전(LULL_START)까지의 데이터로만 기준을 만들어 같은 효과를 다시 잰다.
 - 가짜 업데이트일도 실제와 같은 간격(기준 끝 ~ 평가 시작)을 두고 돌린다.
 - 적합 구간이 데이터 시작(2008-01-01) 이전으로 걸리는 가짜 날짜는 제외하고, 쓴 개수를 결과에 적는다.
입력 : step3/hourly_ccu_by_race.csv, step3/hourly_ccu_fixed.csv, step3/effects_real.csv(비교용)
출력 : step5/prelull_effects.csv, step5/summary.txt
실행 : python step5_prelull.py
"""
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import ccu_models as M

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
OUT = HERE / "step5"
MIN_ROUNDS, MIN_OBS, MIN_KEPT = 3, 100, 2
DATA_START = pd.Timestamp("2008-01-01")
LULL_START = pd.Timestamp("2008-10-02")
CHUNJIE = [(pd.Timestamp("2008-02-06"), pd.Timestamp("2008-02-12"))]
EVENTS = {"3.0.2": (pd.Timestamp("2008-10-23"), pd.Timestamp("2008-11-18")),
          "WotLK": (pd.Timestamp("2008-11-18"), None)}
V2_RANGE = {"WotLK": (12, 31), "3.0.2": (1, 24)}
PLACEBO = pd.date_range("2008-04-24", "2008-09-25", freq="7D")
SERIES = {"all_fixed": "전체 종족(보정)", "stable3": "안정 3종족"}
TREND_WEEKS = (8, 12)


def prelull_effect(y, origin, fit_end, trend_weeks, end=None):
    """fit_end 직전까지만으로 적합 → origin부터 4주 예측. 효과(%) = 실제/예측 - 1"""
    fut = pd.date_range(origin, periods=M.HORIZON, freq="h")
    hist = np.log(y.loc[:fit_end - pd.Timedelta(hours=1)])
    pred = pd.Series(np.exp(M.trend_profile(hist, fut, trend_weeks, CHUNJIE)), index=fut)
    act = y.reindex(fut)
    ok = act.notna() & pred.notna()
    if end is not None:
        ok &= fut < end
    wk = np.arange(M.HORIZON) // M.WEEK
    eff = {}
    for k in range(4):
        m = ok & (wk == k)
        if m.sum() >= MIN_OBS:
            eff[f"w{k+1}"] = (act[m].mean() / pred[m].mean() - 1) * 100
    m12 = ok & (wk <= 1)
    if m12.sum() >= MIN_OBS:
        eff["w1-2"] = (act[m12].mean() / pred[m12].mean() - 1) * 100
    return eff


def baseline_level(y, origin, fit_end, trend_weeks, end=None):
    """1~2주 평가 구간의 (예측 기준선 평균, 실제 평균). prelull_effect의 w1-2와 같은 마스크."""
    fut = pd.date_range(origin, periods=M.HORIZON, freq="h")
    hist = np.log(y.loc[:fit_end - pd.Timedelta(hours=1)])
    pred = pd.Series(np.exp(M.trend_profile(hist, fut, trend_weeks, CHUNJIE)), index=fut)
    act = y.reindex(fut)
    m = act.notna() & pred.notna() & (np.arange(M.HORIZON) // M.WEEK <= 1)
    if end is not None:
        m &= fut < end
    return pred[m].mean(), act[m].mean()


def placebo_effects(y, gap, trend_weeks, dates):
    """가짜 날짜 o마다 fit_end = o - gap. 적합 구간 시작이 DATA_START 이전이면 제외."""
    rows = []
    for o in dates:
        fit_end = o - gap
        if fit_end - pd.Timedelta(weeks=trend_weeks) < DATA_START:
            continue
        for k, x in prelull_effect(y, o, fit_end, trend_weeks, None).items():
            rows.append({"event": o, "fit_end": fit_end, "week": k, "effect": x})
    return pd.DataFrame(rows, columns=["event", "fit_end", "week", "effect"])


def converged(effect, lo, hi, band90):
    return bool(lo - band90 <= effect <= hi + band90)


def load_series():
    H = pd.read_csv(HERE / "step3" / "hourly_ccu_by_race.csv", parse_dates=["hour"], index_col="hour")
    FX = pd.read_csv(HERE / "step3" / "hourly_ccu_fixed.csv", parse_dates=["hour"], index_col="hour")
    H = H.join(FX[["rounds_kept", "all_fixed", "BloodElf_fixed", "stable3_fixed"]])
    out = {}
    for s in SERIES:
        col = "all_fixed" if s == "all_fixed" else "stable3_fixed"
        ok = (H["rounds"] >= MIN_ROUNDS) & (H["rounds_kept"] >= MIN_KEPT)
        out[s] = H[col].where(ok)
    return out


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    ser = load_series()
    rows = []
    for s, y in ser.items():
        for tw in TREND_WEEKS:
            for ev, (o, end) in EVENTS.items():
                eff = prelull_effect(y, o, LULL_START, tw, end)
                pl = placebo_effects(y, o - LULL_START, tw, PLACEBO)
                p12 = pl[pl.week == "w1-2"]["effect"].abs()
                n = len(p12)
                lo, hi = V2_RANGE[ev]
                e = eff["w1-2"]
                band = p12.quantile(.9) if n else np.nan
                # 기존 방식(직전 8주, 기준 끝 = 업데이트 시점)을 같은 시리즈·같은 필터로 다시 계산 (step3 원본 stable3는 보정 전 열이라 직접 비교 불가)
                old8 = prelull_effect(y, o, o, 8, end).get("w1-2", np.nan)
                rows.append({"event": ev, "series": s, "trend_weeks": tw, "fit_end": LULL_START.date(),
                             "w1": eff.get("w1"), "w2": eff.get("w2"), "w3": eff.get("w3"), "w4": eff.get("w4"),
                             "effect_w1-2": e, "band90": band,
                             "p": (1 + (p12 >= abs(e)).sum()) / (1 + n) if n else np.nan,
                             "n_placebo": n, "v2_lo": lo, "v2_hi": hi,
                             "converged": converged(e, lo, hi, band) if n else False,
                             "same_series_old8_w1-2": old8})
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "prelull_effects.csv", index=False, encoding="utf-8-sig")

    def g(ev, s, tw):
        return R[(R.event == ev) & (R.series == s) & (R.trend_weeks == tw)].iloc[0]
    L = ["## STEP 5. 공백기 이전 기준 재추정 (기준 적합 끝 = 2008-10-02, 업데이트 후 1~2주 효과 %)",
         "가짜 날짜는 실제와 같은 간격(3.0.2: 21일, 리치왕: 47일)을 두고 돌렸고, 적합 구간이 2008-01-01 이전인 날짜는 제외했다.", ""]
    for ev in EVENTS:
        L.append(f"[{ev}] 비교 범위(update_project v2): {V2_RANGE[ev][0]}~{V2_RANGE[ev][1]}%")
        for s, name in SERIES.items():
            for tw in TREND_WEEKS:
                r = g(ev, s, tw)
                L.append(f"  {name} / 추세 {tw}주: {r['effect_w1-2']:+.1f}% (가짜 90% 범위 ±{r.band90:.1f}, p={r.p:.2f}, "
                         f"가짜 날짜 {r.n_placebo}개 사용, 수렴={'예' if r.converged else '아니오'})")
        L.append("")
    w = g("WotLK", "all_fixed", 8); w12 = g("WotLK", "all_fixed", 12)
    t = g("3.0.2", "all_fixed", 8)
    yw, ow = ser["all_fixed"], EVENTS["WotLK"][0]
    b8, act = baseline_level(yw, ow, LULL_START, 8)
    b12, _ = baseline_level(yw, ow, LULL_START, 12)
    bold, _ = baseline_level(yw, ow, ow, 8)
    mon = yw["2008-07":"2008-10"].resample("M").mean()
    wk_oct = yw["2008-10-02":"2008-10-29"].resample("W-WED").mean()   # 목요일 시작 주
    trend_txt = " -> ".join(f"{d.month}월 {v:.0f}" for d, v in mon.items())
    L += ["## 기존 step3(직전 8주 기준) vs 공백기 이전 기준 (전체 종족 보정, 추세 8주)",
          f"  리치왕: {w['same_series_old8_w1-2']:+.1f}% -> {w['effect_w1-2']:+.1f}%",
          f"  3.0.2 : {t['same_series_old8_w1-2']:+.1f}% -> {t['effect_w1-2']:+.1f}%", "",
          "## 해석",
          f"  리치왕 효과는 공백기 이전 기준 8주에서 {w['effect_w1-2']:+.1f}%로 기존 {w['same_series_old8_w1-2']:+.1f}%보다 {'작아졌지만' if w['effect_w1-2'] < w['same_series_old8_w1-2'] else '작아지지 않았고'}, "
          f"12주에서는 {w12['effect_w1-2']:+.1f}%로 {'더 크다' if w12['effect_w1-2'] > w['effect_w1-2'] else '비슷하거나 작다'}. "
          f"update_project v2 범위({V2_RANGE['WotLK'][0]}~{V2_RANGE['WotLK'][1]}%)와의 수렴은 "
          f"{'확인됨' if w.converged and w12.converged else '확인되지 않음(기준을 바꿔도 v2 범위와 가짜 범위 밖)'}.",
          f"  원인: 전체 종족(보정) 월평균 CCU는 {trend_txt}으로 7~9월에 이미 하락 추세였다. "
          f"리치왕 1~2주 기준선(예측 평균)은 기존 직전 8주 {bold:.0f}, 공백기 이전 8주 {b8:.0f}, 12주 {b12:.0f} (실제 {act:.0f}).",
          "  즉 기준을 공백기 이전으로 옮겨도 하락 추세를 외삽하므로 기준선은 8주에서 약간 오르는 데 그쳤고, "
          "12주는 7월 고점부터 포함해 하락 추세를 더 가파르게 외삽해 기준선이 오히려 낮아졌다(효과 커짐).",
          f"  CCU에는 update_project v2 플레이 시간(-33%) 같은 10월 단절이 없다(10월 목요일 시작 주 평균 {wk_oct.min():.0f}~{wk_oct.max():.0f}). "
          "그래서 기준 기간을 바꿔도 v2 범위로 내려오지 않는다.",
          "  한계: 8주(감소)와 12주(증가)가 기존 대비 반대 방향이라 효과 크기는 기준 창 선택에 민감하다.",
          "  가짜 날짜 범위는 같은 간격을 두지만 공백기 같은 구조 변화의 외삽 불확실성까지는 담지 못해 과소평가일 수 있다.",
          "  3.0.2는 공백기 중의 패치라 '공백기 수준 유지'도 타당한 반사실이므로, 공백기 이전 기준(기준선 높음, 효과 낮음)과 기존 직전 8주 기준(효과 높음)을 함께 범위로 읽는다."]
    (OUT / "summary.txt").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L)); print(R.round(2).to_string())
