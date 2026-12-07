# -*- coding: utf-8 -*-
"""
STEP 4. 업데이트별 한 장 평가 리포트

한 장에 들어가는 것
 ① 판정   : 업데이트 후 1~2주 동시접속 효과(%), 평소 흔들림 범위(가짜 업데이트일 23개의 90%), p값 → 판정은 주 단위
 ② 실제 vs '업데이트가 없었다면' (일 평균, 업데이트 전 4주 + 후 4주)
 ③ 주별 효과 + 주별 평소 흔들림 범위
 ④ 일별 효과: 효과가 언제 커지고 줄었나. 하루 단위는 흔들림이 커서 판정이 아니라 '모양'을 보는 용도
 ⑤ 결론이 흔들리지 않나: 모델·데이터·종족을 바꿔도 같은 방향인가
 ⑥ 읽을 때 주의할 점
주 결과: 전체 종족(블러드엘프 수집 실패 라운드 제외 보정, step3b) + 패턴+추세 8주 모델

입력: step3/hourly_ccu_by_race.csv, step3/hourly_ccu_fixed.csv, step3/effects_real.csv, step3/effect_by_race.csv
출력: step4/report_2.4.0.png, step4/report_3.0.2.png, step4/report_WotLK.png, step4/daily_effects.csv
실행: python step4_report.py   (step3_update_eval.py, step3c_race_effects.py 다음)
"""
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
import matplotlib.dates as mdates
from matplotlib.lines import Line2D
import ccu_models as M

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
S3 = HERE / "step3"
OUT = HERE / "step4"; OUT.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------ 글꼴·색 (한글 글꼴이 있는 것 중 첫 번째)
for name in ["Pretendard", "Malgun Gothic", "Noto Sans CJK KR", "NanumGothic", "AppleGothic"]:
    if any(f.name == name for f in fm.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
INK, INK2, INK3 = "#0b0b0b", "#52514e", "#8a8984"       # 글자: 진하게 / 보조 / 흐리게
SURF, GRID, BAND = "#fcfcfb", "#ecebe7", "#e4e3de"       # 바탕 / 격자 / 평소 흔들림 범위
BLUE, GRAY = "#2a78d6", "#a3a29d"                        # 강조(범위 밖) / 범위 안
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": .8,
                     "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})

# ------------------------------------------------------------------ 데이터
H = pd.read_csv(S3 / "hourly_ccu_by_race.csv", parse_dates=["hour"], index_col="hour")
FX = pd.read_csv(S3 / "hourly_ccu_fixed.csv", parse_dates=["hour"], index_col="hour")
H = H.join(FX[["rounds_kept", "all_fixed"]])
Y = H["all_fixed"].where((H["rounds"] >= 3) & (H["rounds_kept"] >= 2))      # step3와 같은 기준
REAL = pd.read_csv(S3 / "effects_real.csv")
RACE = pd.read_csv(S3 / "effect_by_race.csv")
MAIN = "패턴+추세 8주(주 모델)"
CHUNJIE = [(pd.Timestamp("2008-02-06"), pd.Timestamp("2008-02-12"))]
PLACEBO = pd.date_range("2008-04-24", "2008-09-25", freq="7D")
DAY_MIN_HOURS = 12

EVENTS = {
    "2.4.0": dict(origin=pd.Timestamp("2008-03-27"), end=None, title="패치 2.4.0 업데이트 평가", date="2008-03-27 (목) 점검",
                  what="새 지역 쿠엘다나스 섬, 태양샘 고원 레이드 추가",
                  notes=["2주차 중 4/3~4/7에 약 105시간 수집이 끊겨 2주차는 따로 계산하지 않음 (1~2주 합산에는 관측된 시간만 사용)",
                         "1주차 +9.5%로 올랐다가 3~4주차는 +4% 수준으로, 평소 흔들림 범위 안으로 돌아옴",
                         "이 시기에는 수집 실패가 없어 보정 전후 결과가 같음 → 보정이 엉뚱한 곳을 바꾸지 않는다는 확인"]),
    "3.0.2": dict(origin=pd.Timestamp("2008-10-23"), end=pd.Timestamp("2008-11-18"), title="패치 3.0.2 업데이트 평가",
                  date="2008-10-23 (목) 점검", what="확장팩 직전 대형 사전 패치 (직업·특성 대규모 변경, 업적 시스템 도입)",
                  range_note="서버 전체 +11~18%",
                  notes=["리치왕 출시 점검(11/18) 전까지 약 3.7주만 평가",
                         "이 기간 수집 라운드의 34%에서 블러드엘프가 통째로 빠짐 → 그 라운드를 빼고 계산 (보정 전에는 -1.9%로 효과가 가려졌음)",
                         "보정 후에도 블러드엘프만 효과가 0 근처(-3.4%), 다른 종족은 +16~25% → 남은 수집 손실 가능성. 그래서 서버 전체 효과는 "
                         "보정 전체(+11.4%)와 안정 3종족(+17.8%) 사이로 봄",
                         "추세를 4주로 짧게 잡으면 직전 하락 흐름이 계속된다고 보고 효과가 +34%까지 커짐 → 8주 모델을 주 결과로 쓰는 이유"]),
    "WotLK": dict(origin=pd.Timestamp("2008-11-18"), end=None, title="리치왕의 분노 출시 평가", date="2008-11-18 (화) 점검, 11/19 오픈",
                  what="확장팩: 만렙 70→80, 새 대륙 노스렌드, 새 직업 죽음의 기사",
                  notes=["보정 전 +81%는 부풀려진 값: 학습 구간(직전 8주)에 블러드엘프 수집 실패가 들어가 '없었다면' 기준선이 낮아졌음",
                         "종족마다 반응이 크게 다름 (트롤 +34% ~ 블러드엘프 +96%). 수집 문제가 없던 언데드도 +74% → 안정 3종족(+55%)만 보면 서버 전체를 작게 잡음",
                         "1년치 데이터라 연말처럼 해마다 반복되는 변화를 따로 뺄 수 없음 → 효과에 섞여 있을 수 있음"]),
}
METHOD = ("방법: 업데이트 직전까지의 데이터만으로 '업데이트가 없었다면'의 4주를 예측(요일×시간 패턴 + 최근 8주 추세)하고 실제와 비교.  "
          "같은 계산을 업데이트가 없던 목요일 23개(4/24~9/25)에 돌려 '평소 흔들림 범위'를 만들고, 그 범위를 넘어야 효과로 판정.")
SOURCE = "WoW Avatar History · 대만 Light's Hope 서버(호드) · /who 수집 약 10분 간격 · 2008년"


def forecast(origin):
    fut = pd.date_range(origin, periods=M.HORIZON, freq="h")
    hist = np.log(Y.loc[:origin - pd.Timedelta(hours=1)])
    return fut, pd.Series(np.exp(M.trend_profile(hist, fut, 8, CHUNJIE)), index=fut)


def daily_effect(origin, end=None):
    """일별 효과(%) — 실제 합 / 예측 합 - 1, 관측 12시간 미만인 날은 비움"""
    fut, pred = forecast(origin)
    act = Y.reindex(fut)
    ok = act.notna() & pred.notna()
    if end is not None:
        ok &= fut < end
    day = np.arange(M.HORIZON) // 24
    d = pd.DataFrame({"a": act.where(ok), "p": pred.where(ok), "day": day})
    g = d.groupby("day")
    eff = (g["a"].sum() / g["p"].sum() - 1) * 100
    return eff.where(g["a"].count() >= DAY_MIN_HOURS)


# 평소 흔들림 범위 (일별): 가짜 업데이트일 23개의 일별 효과 절댓값 90%
PL_DAY = pd.concat([daily_effect(o) for o in PLACEBO], axis=1)
DAY_BAND = PL_DAY.abs().quantile(.9, axis=1)


def real(series, variant, ev, week):
    r = REAL[(REAL.series == series) & (REAL.variant == variant) & (REAL.event == ev) & (REAL.week == week)]
    return None if r.empty else r.iloc[0]


def verdict(e, band, p):
    if p <= 0.05:
        return "효과 있음", BLUE
    if abs(e) > band:
        return "약한 신호 · 범위를 겨우 넘었지만 우연일 가능성을 배제 못 함", INK2
    return "평소 흔들림과 구분되지 않음", INK2


def fmt(x):
    return f"{x:+.1f}%"


rows_out = []
for ev, info in EVENTS.items():
    o, end = info["origin"], info["end"]
    main = real("all_fixed", MAIN, ev, "w1-2")
    n_beat = int(round(main.p * (len(PLACEBO) + 1))) - 1          # 가짜 업데이트일 중 이보다 큰 날 수

    fig = plt.figure(figsize=(16, 10.6))
    gs = fig.add_gridspec(3, 2, height_ratios=[3, 3, 1.15], width_ratios=[1.55, 1], hspace=.42, wspace=.25,
                          left=.055, right=.975, top=.765, bottom=.03)

    # ① 머리말 + 판정 (그림 좌표로 줄 단위 배치)
    L = .055
    fig.text(L, .975, info["title"], fontsize=20, fontweight="bold", color=INK, va="top")
    fig.text(.975, .975, SOURCE, fontsize=9, color=INK3, va="top", ha="right")
    fig.text(L, .932, f"{info['date']}  ·  {info['what']}", fontsize=11.5, color=INK2, va="top")
    vtxt, vcol = verdict(main.effect, main.band90, main.p)
    big = fig.text(L, .830, fmt(main.effect), fontsize=36, fontweight="bold", color=INK, va="baseline")
    fig.canvas.draw()
    x2 = big.get_window_extent().transformed(fig.transFigure.inverted()).x1 + .018
    sub = f"동시접속 효과 (업데이트 후 1~2주)   ·   {vtxt}"
    if info.get("range_note"):
        sub += f"   ·   {info['range_note']}"
    fig.text(x2, .862, sub, fontsize=14, fontweight="bold", color=vcol, va="baseline")
    fig.text(x2, .830, f"업데이트가 없어도 생기는 흔들림 ±{main.band90:.1f}%   ·   p = {main.p:.2f} "
                       f"(가짜 업데이트일 {len(PLACEBO)}개 중 이만큼 큰 날 {n_beat}개)", fontsize=11, color=INK2, va="baseline")
    fig.add_artist(Line2D([L, .975], [.808, .808], color=GRID, lw=1, transform=fig.transFigure))

    # ② 실제 vs '없었다면' (일 평균)
    ax = fig.add_subplot(gs[0, 0])
    hist_idx = pd.date_range(o - pd.Timedelta(weeks=4), o - pd.Timedelta(hours=1), freq="h")
    fit = pd.Series(np.exp(M.trend_profile(np.log(Y.loc[:o - pd.Timedelta(hours=1)]), hist_idx, 8, CHUNJIE)), index=hist_idx)
    fut, pred = forecast(o)
    act_f = Y.reindex(fut); okf = act_f.notna() & pred.notna()
    if end is not None:
        okf &= fut < end
    pre_a = Y.reindex(hist_idx).where(fit.notna())
    da = pd.concat([pre_a, act_f.where(okf)]).resample("D").mean()
    dp_pre = fit.where(pre_a.notna()).resample("D").mean()
    dp_post = pred.where(okf).resample("D").mean()
    for k in range(4):
        b = real("all_fixed", MAIN, ev, f"w{k+1}")
        bw = b.band90 if b is not None else REAL[(REAL.series == "all_fixed") & (REAL.variant == MAIN) & (REAL.week == f"w{k+1}")].band90.iloc[0]
        seg = dp_post[(dp_post.index >= o + pd.Timedelta(weeks=k)) & (dp_post.index < o + pd.Timedelta(weeks=k + 1))].dropna()
        if len(seg):
            ax.fill_between(seg.index, seg * (1 - bw / 100), seg * (1 + bw / 100), color=BAND, lw=0,
                            label="평소 흔들림 범위 (가짜 업데이트일 90%)" if k == 0 else None)
    ax.plot(dp_pre.index, dp_pre, color=BLUE, lw=2, alpha=.45)
    ax.plot(dp_post.index, dp_post, color=BLUE, lw=2, label="업데이트가 없었다면 (전: 맞춤 / 후: 예측)")
    ax.plot(da.index, da, color=INK, lw=1.4, marker="o", ms=3.2, label="실제 (일 평균 동시접속)")
    ax.axvline(o, color=INK, lw=1)
    ax.text(o, 1.0, " 업데이트", transform=ax.get_xaxis_transform(), fontsize=9, color=INK, va="top")
    if end is not None:
        ax.axvline(end, color=INK3, lw=1)
        ax.text(end, 1.0, "리치왕 점검 (평가 끝) ", transform=ax.get_xaxis_transform(), fontsize=9, color=INK3, va="top", ha="right")
    ax.set_ylabel("동시접속 (명)"); ax.set_ylim(bottom=0)
    ax.set_title("실제 vs '업데이트가 없었다면' (일 평균)", loc="left", fontsize=12, color=INK, fontweight="bold")
    ax.legend(fontsize=8.5, loc="lower left", frameon=False)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d"))

    # ③ 주별 효과
    ax = fig.add_subplot(gs[0, 1])
    for k in range(4):
        b = real("all_fixed", MAIN, ev, f"w{k+1}")
        bw = REAL[(REAL.series == "all_fixed") & (REAL.variant == MAIN) & (REAL.week == f"w{k+1}")].band90.iloc[0]
        if b is None:
            ax.text(k, 0, "수집 중단\n(계산 안 함)", ha="center", va="center", fontsize=9, color=INK2)
            continue
        ax.bar(k, 2 * bw, bottom=-bw, width=.62, color=BAND, lw=0)
        out = abs(b.effect) > b.band90
        ax.bar(k, b.effect, width=.34, color=BLUE if out else GRAY, lw=0)
        ax.text(k, b.effect + (1 if b.effect >= 0 else -1) * max(1.2, abs(b.effect) * .04), fmt(b.effect),
                ha="center", va="bottom" if b.effect >= 0 else "top", fontsize=10, color=INK, fontweight="bold")
    ax.axhline(0, color=INK2, lw=.8)
    ax.set_xticks(range(4)); ax.set_xticklabels(["1주차", "2주차", "3주차", "4주차"])
    ax.set_ylabel("효과 (%)")
    ax.set_title("주별 효과 (회색: 평소 흔들림 범위 · 파랑: 범위 밖)", loc="left", fontsize=12, color=INK, fontweight="bold")
    lo, hi = ax.get_ylim(); ax.set_ylim(min(lo, -12), hi * 1.12)

    # ④ 일별 효과 (모양)
    ax = fig.add_subplot(gs[1, 0])
    de = daily_effect(o, end)
    x = np.arange(1, 29)
    ax.fill_between(x, -DAY_BAND.values, DAY_BAND.values, color=BAND, lw=0)
    ax.plot(x, de.values, color=BLUE, lw=2, marker="o", ms=4.5)
    ax.text(1.3, -DAY_BAND.iloc[0] * .55, "평소 흔들림 범위", fontsize=8.5, color=INK2, va="center")
    for wk in (7.5, 14.5, 21.5):
        ax.axvline(wk, color=GRID, lw=1.2)
    ax.axhline(0, color=INK2, lw=.8)
    if end is not None:
        cut = (end - o).days + .5
        ax.axvspan(cut, 28.5, color=GRID, alpha=.6, lw=0)
        ax.text((cut + 28.5) / 2, .5, "평가\n안 함", transform=ax.get_xaxis_transform(), fontsize=8,
                color=INK3, va="center", ha="center")
    ax.set_xlim(.5, 28.5); ax.set_xticks([1, 4, 7, 8, 11, 14, 15, 18, 21, 22, 25, 28])
    ax.set_xlabel("업데이트 후 날짜 (일)"); ax.set_ylabel("효과 (%)")
    ax.set_title("일별 효과 — 효과가 언제 커지고 줄었나 (하루 단위는 흔들림이 커서 판정은 주 단위로)", loc="left",
                 fontsize=12, color=INK, fontweight="bold")
    for i, v in enumerate(de.values, 1):
        rows_out.append({"event": ev, "day": i, "date": (o + pd.Timedelta(days=i - 1)).date(), "effect_pct": v,
                         "placebo_band90": DAY_BAND.iloc[i - 1]})

    # ⑤ 결론이 흔들리지 않나
    ax = fig.add_subplot(gs[1, 1])
    checks = [("주 결과 (보정·8주)", real("all_fixed", MAIN, ev, "w1-2"), True),
              ("모델: 추세 4주", real("all_fixed", "패턴+추세 4주", ev, "w1-2"), False),
              ("모델: 추세 12주", real("all_fixed", "패턴+추세 12주", ev, "w1-2"), False),
              ("모델: 신경망(MLP)", real("all_fixed", "신경망(MLP)", ev, "w1-2"), False),
              ("데이터: 안정 3종족", real("stable3", MAIN, ev, "w1-2"), False),
              ("데이터: 보정 없음", real("all", MAIN, ev, "w1-2"), False)]
    pts = [(lab, r.effect, r.band90, bold) for lab, r, bold in checks if r is not None]
    for nm in ["블러드엘프(보정)", "언데드", "오크", "타우렌", "트롤"]:
        r = RACE[RACE["종족"] == nm].iloc[0]
        pts.append((f"종족: {nm}", r[ev], r["가짜 90% 범위(±%)"], False))
    yy = np.arange(len(pts))[::-1]
    for (lab, e, bw, bold), y_ in zip(pts, yy):
        ax.plot([-bw, bw], [y_, y_], color=BAND, lw=7, solid_capstyle="butt")
        out = abs(e) > bw
        ax.scatter([e], [y_], s=70 if bold else 46, color=BLUE if out else SURF, edgecolor=BLUE if out else GRAY,
                   linewidth=1.8, zorder=3)
        ax.text(e, y_ + .32, fmt(e), ha="center", va="bottom", fontsize=8.5, color=INK, fontweight="bold" if bold else "normal")
    ax.axvline(0, color=INK2, lw=.8)
    ax.axhline(yy[5] - .5, color=GRID, lw=1.2)
    ax.set_yticks(yy); ax.set_yticklabels([p[0] for p in pts], fontsize=9)
    for t, (lab, *_r, bold) in zip(ax.get_yticklabels(), pts):
        t.set_fontweight("bold" if bold else "normal"); t.set_color(INK if bold else INK2)
    ax.grid(axis="y", visible=False)
    xs = [p[1] for p in pts] + [p[2] for p in pts] + [-p[2] for p in pts]
    pad = (max(xs) - min(xs)) * .08
    ax.set_xlim(min(xs) - pad, max(xs) + pad); ax.set_ylim(-.7, len(pts) + .2)
    ax.set_xlabel("업데이트 후 1~2주 효과 (%) · 회색 = 각 기준의 평소 흔들림 범위 · 채운 점 = 범위 밖")
    ax.set_title("결론이 흔들리지 않나 (모델·데이터·종족 바꿔보기)", loc="left", fontsize=12, color=INK, fontweight="bold")

    # ⑥ 주의할 점 + 방법
    ft = fig.add_subplot(gs[2, :]); ft.axis("off")
    ft.text(0, 1.0, "읽을 때 주의할 점", fontsize=11.5, fontweight="bold", color=INK, va="top")
    for i, n in enumerate(info["notes"]):
        ft.text(0, .80 - i * .19, "·  " + n, fontsize=10, color=INK2, va="top")
    ft.text(0, -.05, METHOD, fontsize=9, color=INK3, va="top")

    fig.savefig(OUT / f"report_{ev}.png", dpi=130, facecolor=SURF)
    plt.close(fig)
    print(f"[{ev}] 1~2주 {fmt(main.effect)} (±{main.band90:.1f}, p={main.p:.2f}) → {vtxt}  저장: report_{ev}.png")

pd.DataFrame(rows_out).to_csv(OUT / "daily_effects.csv", index=False, encoding="utf-8-sig")
print("일별 평소 흔들림 범위(±%): 평균", round(DAY_BAND.mean(), 1), "/ 범위", round(DAY_BAND.min(), 1), "~", round(DAY_BAND.max(), 1))
print("저장 완료:", OUT)
