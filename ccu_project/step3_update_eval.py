# -*- coding: utf-8 -*-
"""
STEP 3. 업데이트 효과 평가

방법
 - 업데이트 직전까지의 데이터로 '업데이트가 없었다면'의 동시접속을 예측하고(반사실 예측),
   업데이트 뒤 실제 값과 비교한다.  효과(%) = 실제 평균 / 예측 평균 - 1   (주 단위)
 - 판단 기준(가짜 업데이트일): 업데이트가 없던 4/24~9/25의 목요일 23개를 업데이트일이라고 치고
   똑같은 절차를 돌린다. 여기서 나온 '효과'는 전부 우연이므로, 진짜 효과가 이 범위를 넘어야 효과라고 말한다.
   p값 = (가짜 효과의 절댓값이 진짜 이상인 개수 + 1) / (가짜 개수 + 1)
   ※ 가짜 날짜들은 4주 예측 기간이 서로 겹쳐 완전히 독립은 아니므로 p값은 대략적인 기준으로 읽는다.
 - 확인(결론이 흔들리지 않는지)
    · 모델    : 주 모델 '패턴+추세(최근 8주)' / 추세 기간 4주·12주 / 신경망(MLP)
    · 데이터  : [주 결과] 전체 종족(블러드엘프 수집 실패 라운드 제외, step3b)
                [확인] 수집이 1년 내내 안정적이던 오크·타우렌·트롤 / [참고] 전체 종족(보정 없음)
                10/23 이후 일부 라운드에서 블러드엘프가 통째로 빠졌다 (10/23~11/5 라운드의 34%, 확장 후 8%).
                보정 없는 전체 종족은 3.0.2 효과를 가리고(측정 구간이 깎임) 리치왕 효과를 부풀린다(학습 구간이 깎여 기준선이 낮아짐).
    · 대표성  : 수집 문제가 없던 2.4.0에서 블러드엘프·언데드·안정 3종족의 효과가 비슷한지
 - 분해: 평일/주말 × 새벽/낮/저녁 시간대별 효과 (업데이트 후 1~2주)

입력 : step3/hourly_ccu_by_race.csv (step3_prep_race.py 결과), step3/hourly_ccu_fixed.csv (step3b_fix_rounds.py 결과)
출력 : step3/ 폴더
실행 : python step3_update_eval.py
"""
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import ccu_models as M

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
OUT = HERE / "step3"; OUT.mkdir(parents=True, exist_ok=True)
H = pd.read_csv(OUT / "hourly_ccu_by_race.csv", parse_dates=["hour"], index_col="hour")
FX = pd.read_csv(OUT / "hourly_ccu_fixed.csv", parse_dates=["hour"], index_col="hour")
H = H.join(FX[["rounds_kept", "all_fixed", "BloodElf_fixed", "stable3_fixed"]])
MIN_ROUNDS, MIN_OBS = 3, 100
MIN_KEPT = 2      # 보정 시리즈: 실패 라운드를 뺀 뒤 남은 라운드가 2개 이상인 시간만 사용
CHUNJIE = [(pd.Timestamp("2008-02-06"), pd.Timestamp("2008-02-12"))]

EVENTS = {   # 이름: (기준 시점 = 업데이트 점검 시작일 0시, 평가를 끊을 시점)
    "2.4.0": (pd.Timestamp("2008-03-27"), None),
    "3.0.2": (pd.Timestamp("2008-10-23"), pd.Timestamp("2008-11-18")),   # 리치왕 출시 점검 전까지만
    "WotLK": (pd.Timestamp("2008-11-18"), None),
}
EVENT_KO = {"2.4.0": "패치 2.4.0 (3/27)", "3.0.2": "패치 3.0.2 (10/23)", "WotLK": "리치왕 출시 (11/18 점검, 11/19 오픈)"}
PLACEBO = pd.date_range("2008-04-24", "2008-09-25", freq="7D")
SERIES = {"all_fixed": "[주 결과] 전체 종족(실패 라운드 제외 보정)",
          "stable3": "[확인] 안정 3종족(오크·타우렌·트롤)",
          "all": "[참고] 전체 종족(보정 없음)"}
VARIANTS = {   # 이름: 예측 함수
    "패턴+추세 8주(주 모델)": lambda h, f: M.trend_profile(h, f, 8, CHUNJIE),
    "패턴+추세 4주": lambda h, f: M.trend_profile(h, f, 4, CHUNJIE),
    "패턴+추세 12주": lambda h, f: M.trend_profile(h, f, 12, CHUNJIE),
    "신경망(MLP)": lambda h, f: M.mlp(h, f),
}
MAIN_MODEL = "패턴+추세 8주(주 모델)"

log = []
def say(m=""):
    print(m); log.append(str(m))


def series(col):
    ok = H["rounds"] >= MIN_ROUNDS
    if col.endswith("_fixed"):
        ok &= H["rounds_kept"] >= MIN_KEPT
    return H[col].where(ok)


def run(y, fn, origin, end=None):
    """기준 시점에서 4주 예측 → 주별 효과(%)와 1~2주 합산 효과, 시간별 실제·예측"""
    fut = pd.date_range(origin, periods=M.HORIZON, freq="h")
    hist = np.log(y.loc[:origin - pd.Timedelta(hours=1)])
    pred = pd.Series(np.exp(fn(hist, fut)), index=fut)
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
    return eff, act.where(ok), pred.where(ok)


# ------------------------------------------------------------------ 1) 가짜 업데이트일(판단 기준)과 진짜 업데이트
rows = []
keep = {}
for s in SERIES:
    y = series(s)
    for v, fn in VARIANTS.items():
        for o in PLACEBO:
            e, _, _ = run(y, fn, o)
            rows += [{"series": s, "variant": v, "kind": "placebo", "event": str(o.date()), "week": k, "effect": x} for k, x in e.items()]
        for ev, (o, end) in EVENTS.items():
            e, a, p = run(y, fn, o, end)
            keep[(s, v, ev)] = (a, p)
            rows += [{"series": s, "variant": v, "kind": "real", "event": ev, "week": k, "effect": x} for k, x in e.items()]
R = pd.DataFrame(rows)
R.to_csv(OUT / "effects_all.csv", index=False, encoding="utf-8-sig")

pl = R[R.kind == "placebo"]
band = pl.groupby(["series", "variant", "week"])["effect"].apply(lambda e: e.abs().quantile(.9)).rename("band90")
def pval(r):
    e = pl[(pl.series == r.series) & (pl.variant == r.variant) & (pl.week == r.week)]["effect"].abs()
    return (1 + (e >= abs(r.effect)).sum()) / (1 + len(e))
real = R[R.kind == "real"].copy()
real["band90"] = [band.get((r.series, r.variant, r.week), np.nan) for r in real.itertuples()]
real["p"] = [pval(r) for r in real.itertuples()]
real["beyond_band"] = real.effect.abs() > real.band90
real.to_csv(OUT / "effects_real.csv", index=False, encoding="utf-8-sig")

WEEKS = ["w1", "w2", "w3", "w4", "w1-2"]
def table(s, v):
    t = real[(real.series == s) & (real.variant == v)].pivot(index="event", columns="week", values="effect")
    b = real[(real.series == s) & (real.variant == v)].pivot(index="event", columns="week", values="band90")
    pv = real[(real.series == s) & (real.variant == v)].pivot(index="event", columns="week", values="p")
    cols = [w for w in WEEKS if w in t.columns]
    out = t[cols].round(1).astype(str) + " (±" + b[cols].round(1).astype(str) + ", p=" + pv[cols].round(2).astype(str) + ")"
    out = out.where(t[cols].notna())          # pandas 버전에 따라 빈칸이 'nan'으로 찍히는 것 방지
    return out.reindex(list(EVENTS)).fillna("-")

say("## 업데이트 효과: 실제 / '없었다면' 예측 - 1 (%)   괄호: 가짜 업데이트일 23개의 90% 범위, p값")
for s_, name in SERIES.items():
    say(f"\n## {name}, {MAIN_MODEL}")
    say(table(s_, MAIN_MODEL).to_string())

say("\n## 확인 2: 모델·추세 기간·데이터를 바꿔도 결론이 같은가 (업데이트 후 1~2주 합산 효과 %, *: 가짜 업데이트일 90% 범위 밖)")
rob = real[real.week == "w1-2"].copy()
rob["txt"] = rob.effect.round(1).astype(str) + np.where(rob.beyond_band, "*", "")
rt = rob.pivot_table(index=["series", "variant"], columns="event", values="txt", aggfunc="first")[list(EVENTS)]
rt.index = [f"{SERIES[s]} / {v}" for s, v in rt.index]
say(rt.to_string())
rt.to_csv(OUT / "robustness_w1-2.csv", encoding="utf-8-sig")

# ------------------------------------------------------------------ 2) 대표성: 2.4.0 때 종족별 효과
say("\n## 확인 3: 수집 문제가 없던 2.4.0에서 종족별 효과가 비슷한가 (패턴+추세 8주, 1~2주 합산 %)")
rep = []
for col, name in [("BloodElf", "블러드엘프"), ("Undead", "언데드"), ("stable3", "안정 3종족"), ("all", "전체")]:
    y = series(col); fn = VARIANTS[MAIN_MODEL]
    plc = [run(y, fn, o)[0].get("w1-2") for o in PLACEBO]
    plc = np.abs([x for x in plc if x is not None])
    e = run(y, fn, *EVENTS["2.4.0"])[0]["w1-2"]
    rep.append({"종족": name, "효과(%)": round(e, 1), "가짜 90% 범위(±%)": round(np.quantile(plc, .9), 1)})
rep = pd.DataFrame(rep); say(rep.to_string(index=False)); rep.to_csv(OUT / "representativeness_240.csv", index=False, encoding="utf-8-sig")

# ------------------------------------------------------------------ 3) 분해: 시간대별 효과 (주 결과, 1~2주)
def block(idx):
    we = np.where(idx.dayofweek >= 5, "주말", "평일")
    hb = np.select([(idx.hour >= 2) & (idx.hour < 10), (idx.hour >= 10) & (idx.hour < 18)], ["새벽(2~9시)", "낮(10~17시)"], "저녁(18~1시)")
    return pd.Index([f"{a} {b}" for a, b in zip(we, hb)])
order = [f"{w} {b}" for w in ["평일", "주말"] for b in ["새벽(2~9시)", "낮(10~17시)", "저녁(18~1시)"]]
DEC = {}
for s_ in SERIES:
    dec = []
    for ev in EVENTS:
        a, p = keep[(s_, MAIN_MODEL, ev)]
        first2 = (np.arange(len(a)) // M.WEEK) <= 1
        ap = pd.DataFrame({"a": a[first2], "p": p[first2]}).dropna()
        g = ap.groupby(block(ap.index))
        dec.append(((g["a"].sum() / g["p"].sum() - 1) * 100).rename(ev))
    DEC[s_] = pd.concat(dec, axis=1).round(1).reindex(order)
    say(f"\n## 분해: 시간대별 효과 ({SERIES[s_]}, {MAIN_MODEL}, 업데이트 후 1~2주, %)"); say(DEC[s_].to_string())
    DEC[s_].to_csv(OUT / f"effect_by_timeblock_{s_}.csv", encoding="utf-8-sig")

# ------------------------------------------------------------------ 3-1) 수집 실패 확인: 종족 비율이 갑자기 바뀌었나
# 같은 서버에서 종족 구성은 몇 주 만에 크게 바뀌지 않는다. 블러드엘프/안정 3종족 비율이 갑자기 떨어지면 수집이 빠진 것.
Hh = H[H["rounds"] >= MIN_ROUNDS]
Wk = Hh[["BloodElf", "Undead", "stable3", "all"]].resample("W-WED").mean()
Wk["BE_ratio"] = Wk["BloodElf"] / Wk["stable3"]; Wk["UD_ratio"] = Wk["Undead"] / Wk["stable3"]
Hk = H[(H["rounds"] >= MIN_ROUNDS) & (H["rounds_kept"] >= MIN_KEPT)]
Wk["BE_ratio_fixed"] = (Hk["BloodElf_fixed"].resample("W-WED").mean() / Hk["stable3_fixed"].resample("W-WED").mean())
say("\n## 수집 실패 확인: 주별 블러드엘프·언데드 접속자 ÷ 안정 3종족 (평소와 크게 다르면 수집 문제)")
say(Wk.loc["2008-09-01":"2008-12-10"].round(2).to_string())
Wk.to_csv(OUT / "weekly_race_ratio.csv", encoding="utf-8-sig")

# ------------------------------------------------------------------ 4) 그래프 (글자는 영어: 어느 PC에서나 보이도록)
EV_EN = {"2.4.0": "Patch 2.4.0 (3/27)", "3.0.2": "Patch 3.0.2 (10/23)", "WotLK": "WotLK launch (11/18)"}
SFX = {"all": "all_races", "all_fixed": "all_races_fixed", "stable3": "stable3"}
for s_ in SERIES:
    y = series(s_)
    # (a) 실제 vs '없었다면' (일 평균) + 가짜 업데이트일 90% 범위
    fig, axes = plt.subplots(3, 1, figsize=(13, 11))
    for ax, (ev, (o, end)) in zip(axes, EVENTS.items()):
        hist_idx = pd.date_range(o - pd.Timedelta(weeks=4), o - pd.Timedelta(hours=1), freq="h")
        fit = pd.Series(np.exp(M.trend_profile(np.log(y.loc[:o - pd.Timedelta(hours=1)]), hist_idx, 8, CHUNJIE)), index=hist_idx)
        a, p = keep[(s_, MAIN_MODEL, ev)]
        pre_a = y.reindex(hist_idx).where(fit.notna())
        da = pd.concat([pre_a, a]).resample("D").mean(); dp = pd.concat([fit.where(pre_a.notna()), p]).resample("D").mean()
        ax.plot(da.index, da, "o-", color="k", ms=3, lw=1, label="actual (daily mean CCU)")
        ax.plot(dp.index, dp, color="#2563eb", lw=2, label="'no update' model (fit before, forecast after)")
        for k in range(4):
            b = band.get((s_, MAIN_MODEL, f"w{k+1}"))
            seg = dp[(dp.index >= o + pd.Timedelta(weeks=k)) & (dp.index < o + pd.Timedelta(weeks=k + 1))]
            if b is not None and len(seg):
                ax.fill_between(seg.index, seg * (1 - b / 100), seg * (1 + b / 100), color="#93c5fd", alpha=.35, lw=0,
                                label="placebo 90% range" if k == 0 else None)
        ax.axvline(o, color="#dc2626", lw=1.5); ax.set_title(f"{EV_EN[ev]} - {SFX[s_]}"); ax.legend(fontsize=8, loc="upper left")
        if end is not None:
            ax.axvline(end, color="#dc2626", lw=1, ls="--")
    fig.tight_layout(); fig.savefig(OUT / f"01_actual_vs_counterfactual_{SFX[s_]}.png", dpi=120); plt.close(fig)

    # (b) 가짜 업데이트일 효과 분포 vs 진짜 효과
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
    pm = pl[(pl.series == s_) & (pl.variant == MAIN_MODEL)]
    for ax, ev in zip(axes, EVENTS):
        for i, w in enumerate(["w1", "w2", "w3", "w4"]):
            e = pm[pm.week == w]["effect"]
            ax.scatter(np.full(len(e), i) + np.random.default_rng(i).uniform(-.12, .12, len(e)), e, color="#9ca3af", s=14,
                       label="placebo dates (23)" if i == 0 else None)
            r = real[(real.series == s_) & (real.variant == MAIN_MODEL) & (real.event == ev) & (real.week == w)]
            if len(r):
                ax.scatter([i], r.effect, color="#dc2626", s=70, marker="D", zorder=3, label="real update" if i == 0 else None)
        ax.axhline(0, color="k", lw=.8); ax.set_xticks(range(4)); ax.set_xticklabels(["week 1", "week 2", "week 3", "week 4"])
        ax.set_title(f"{EV_EN[ev]} - {SFX[s_]}"); ax.legend(fontsize=8)
    axes[0].set_ylabel("effect on weekly CCU (%)")
    fig.tight_layout(); fig.savefig(OUT / f"02_placebo_vs_real_{SFX[s_]}.png", dpi=120); plt.close(fig)

# (c) 시간대별 효과
BL_EN = {"새벽(2~9시)": "dawn 2-9", "낮(10~17시)": "day 10-17", "저녁(18~1시)": "evening 18-1"}
fig, axes = plt.subplots(1, len(SERIES), figsize=(7.5 * len(SERIES), 4.2), sharey=True)
for ax, s_ in zip(axes, SERIES):
    D = DEC[s_]
    lab = [("Weekday " if r.startswith("평일") else "Weekend ") + BL_EN[r.split(" ", 1)[1]] for r in D.index]
    x = np.arange(len(D)); wdt = 0.27
    for i, ev in enumerate(EVENTS):
        ax.bar(x + (i - 1) * wdt, D[ev], wdt, label=EV_EN[ev])
    ax.axhline(0, color="k", lw=.8); ax.set_xticks(x); ax.set_xticklabels(lab, fontsize=7, rotation=20)
    ax.set_title(f"Effect by time block, weeks 1-2 - {SFX[s_]}"); ax.legend(fontsize=8)
axes[0].set_ylabel("effect (%)")
fig.tight_layout(); fig.savefig(OUT / "03_effect_by_timeblock.png", dpi=120); plt.close(fig)

# (d) 수집 실패 확인: 종족 비율
fig, ax = plt.subplots(figsize=(13, 3.8))
ax.plot(Wk.index, Wk["BE_ratio"], marker="o", ms=3, color="#9ca3af", label="Blood Elf / stable 3 races (before fix)")
ax.plot(Wk.index, Wk["BE_ratio_fixed"], marker="o", ms=3, color="#2563eb", label="Blood Elf / stable 3 races (failed rounds removed)")
ax.plot(Wk.index, Wk["UD_ratio"], marker="o", ms=3, label="Undead / stable 3 races")
for ev, (o, _) in EVENTS.items():
    ax.axvline(o, color="#dc2626", lw=1); ax.text(o, ax.get_ylim()[1] * .98, " " + EV_EN[ev], color="#dc2626", fontsize=8, va="top")
ax.set_ylabel("weekly CCU ratio"); ax.set_title("Collection check: race ratio should be stable week to week"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(OUT / "04_race_ratio_check.png", dpi=120); plt.close(fig)

(OUT / "summary.txt").write_text("\n".join(log), encoding="utf-8")
print(f"\n저장 완료: {OUT}")
