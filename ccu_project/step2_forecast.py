# -*- coding: utf-8 -*-
"""
STEP 2. 동시접속 예측 모델 비교 (업데이트 평가에 쓸 '업데이트가 없었다면' 모델 고르기)

핵심 조건
 - 업데이트 평가에서는 업데이트 이후의 실제 값을 입력으로 쓸 수 없다 (쓰면 모델이 효과까지 따라간다).
   그래서 모든 모델은 '기준 시점까지의 데이터만 보고 4주(672시간) 뒤까지 한 번에' 예측한다.
 - 채점은 업데이트가 없는 기간에서만 한다: 2.4.0(3/27) 4주 뒤인 4/24부터 3.0.2(10/23) 직전까지,
   매주 목요일 0시를 기준 시점으로 바꿔 가며(롤링) 학습 → 4주 예측 → 실제와 비교.
 - 업데이트 효과는 주 단위 평균 접속자로 잴 것이므로, 주 단위 평균의 오차(%)를 주 지표로 쓴다.
   이 오차의 크기가 곧 3단계에서 '이 정도 차이는 우연히도 나온다'는 기준이 된다.

비교 모델 (쉬운 것부터)
 1) 지난주 그대로      : 기준 시점 직전 1주의 같은 요일·시각 값을 4주 동안 반복
 2) 최근 4주 중앙값    : 직전 4주의 같은 요일·시각 값의 중앙값
 3) 주간 패턴 + 추세   : 최근 8주로 '요일×시각 패턴(168칸) + 직선 추세'를 회귀로 맞춰 연장 (로그 스케일)
 4) 그래디언트 부스팅  : 주별 수준은 최근 8주 추세로 연장하고, 주 안의 모양(요일·시각·춘절)은 부스팅 트리로 학습
                         LightGBM이 있으면 LightGBM, 없으면 scikit-learn HistGradientBoosting
 5) 신경망(MLP)       : 직전 4주(672시간)를 넣으면 다음 4주(672시간)를 한 번에 내놓는 다층 퍼셉트론 (N-BEATS 방식의 단순형)

입력 : step1/hourly_ccu.csv
출력 : step2/ 폴더 (채점표, 요약, 그래프)
실행 : python step2_forecast.py
"""
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.neural_network import MLPRegressor

warnings.filterwarnings("ignore")
try:
    from lightgbm import LGBMRegressor
    def make_gbm():
        return LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=20, verbose=-1, random_state=0)
    GBM_NAME = "LightGBM"
except ImportError:
    from sklearn.ensemble import HistGradientBoostingRegressor
    def make_gbm():
        return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0)
    GBM_NAME = "HistGradientBoosting"

HERE = Path(__file__).resolve().parent
OUT = HERE / "step2"; OUT.mkdir(parents=True, exist_ok=True)
HORIZON = 672                      # 4주
WEEK = 168
TREND_WEEKS = 8                    # 추세를 맞출 최근 기간
MIN_ROUNDS = 3                     # 1시간에 라운드가 3회 미만이면 불완전한 시간으로 보고 비움
ORIGINS = pd.date_range("2008-04-24", "2008-09-25", freq="7D")   # 목요일 0시, 4주 예측이 10/23 전에 끝나도록
CHUNJIE = (pd.Timestamp("2008-02-06"), pd.Timestamp("2008-02-12"))

log = []
def say(m=""):
    print(m); log.append(str(m))

# ------------------------------------------------------------------ 데이터
H = pd.read_csv(HERE / "step1" / "hourly_ccu.csv", parse_dates=["hour"], index_col="hour")
y = H["ccu"].where(H["rounds"] >= MIN_ROUNDS)          # 실제 값 (빈칸 = 수집 없음/불완전)
ly = np.log(y)
how = pd.Series(H.index.dayofweek * 24 + H.index.hour, index=H.index)   # 주 안의 몇 번째 시간(0~167)

def fill(s):
    """빈 시간을 앞선 주의 같은 요일·시각 값으로 채움 (입력용. 채점에는 쓰지 않음)"""
    f = s.copy()
    for k in range(1, 5):
        f = f.fillna(s.shift(WEEK * k))
    f = f.fillna(how[f.index].map(s.groupby(how[s.index]).median()))
    return f.interpolate(limit_direction="both")   # 목요일 오전 정기점검처럼 매주 비는 시간은 앞뒤 값으로 이어 줌 (채점 대상 아님)

def weekly_level_trend(f, fut_idx):
    """최근 8주 주별 평균 수준(로그)에 직선을 맞춰 미래 주의 수준을 연장"""
    w = f.iloc[-WEEK * TREND_WEEKS:].values.reshape(TREND_WEEKS, WEEK).mean(1)
    b = np.polyfit(np.arange(TREND_WEEKS), w, 1)
    k = np.arange(len(fut_idx)) // WEEK + TREND_WEEKS
    return np.polyval(b, k)

# ------------------------------------------------------------------ 모델: (기준 시점 이전 로그 값, 미래 시간) -> 예측(로그)
def m_naive1(hist, fut):
    f = fill(hist)
    last = pd.Series(f.iloc[-WEEK:].values, index=how[f.index[-WEEK:]].values)
    return last.reindex(how[fut].values).values

def m_naive4(hist, fut):
    f = fill(hist).iloc[-WEEK * 4:]
    prof = f.groupby(how[f.index].values).median()
    return prof.reindex(how[fut].values).values

def m_trend_profile(hist, fut):
    h = hist.iloc[-WEEK * TREND_WEEKS:]
    obs = h.notna().values
    t0 = h.index[0]
    def X(idx):
        D = np.zeros((len(idx), WEEK)); D[np.arange(len(idx)), how[idx].values] = 1
        t = ((idx - t0) / pd.Timedelta(hours=WEEK)).values.astype(float)
        return np.column_stack([D, t])
    beta, *_ = np.linalg.lstsq(X(h.index)[obs], h.values[obs], rcond=None)
    return X(fut) @ beta

def m_gbm(hist, fut):
    f = fill(hist)
    # 기준 시점에서 거꾸로 168시간씩 묶어 주별 수준을 구함 (마지막 묶음이 기준 시점 직전 1주)
    n = len(f) // WEEK * WEEK
    g = f.iloc[-n:]
    level = np.repeat(g.values.reshape(-1, WEEK).mean(1), WEEK)
    resid = g.values - level
    obs = hist.iloc[-n:].notna().values                        # 실제로 관측된 시간만 학습
    def feats(idx):
        cj = ((idx >= CHUNJIE[0]) & (idx < CHUNJIE[1])).astype(int)
        return np.column_stack([idx.hour, idx.dayofweek, how[idx].values, cj])
    m = make_gbm(); m.fit(feats(g.index)[obs], resid[obs])
    return weekly_level_trend(f, fut) + m.predict(feats(fut))

def m_mlp(hist, fut, stride=6):
    f = fill(hist).values
    Xs, Ys = [], []
    for i in range(HORIZON, len(f) - HORIZON + 1, stride):
        x = f[i - HORIZON:i]; c = x.mean()
        Xs.append(x - c); Ys.append(f[i:i + HORIZON] - c)
    net = MLPRegressor(hidden_layer_sizes=(128,), alpha=1e-2, early_stopping=True, validation_fraction=0.15,
                       max_iter=400, random_state=0)
    net.fit(np.array(Xs), np.array(Ys))
    x = f[-HORIZON:]; c = x.mean()
    return net.predict((x - c)[None, :])[0] + c

MODELS = {"지난주 그대로": m_naive1, "최근 4주 중앙값": m_naive4, "주간 패턴+추세": m_trend_profile,
          f"부스팅({GBM_NAME})": m_gbm, "신경망(MLP)": m_mlp}

# ------------------------------------------------------------------ 롤링 백테스트
rows, keep = [], {}
for o in ORIGINS:
    hist = ly.loc[:o - pd.Timedelta(hours=1)]
    fut = pd.date_range(o, periods=HORIZON, freq="h")
    act = y.reindex(fut)
    for name, fn in MODELS.items():
        pred = np.exp(fn(hist, fut))
        p = pd.Series(pred, index=fut)
        ok = act.notna()
        wape = (p[ok] - act[ok]).abs().sum() / act[ok].sum() * 100
        for k in range(4):
            m = ok & (np.arange(HORIZON) // WEEK == k)
            if m.sum() < 100:                    # 그 주에 관측이 너무 적으면 채점하지 않음
                continue
            err = (p[m].mean() - act[m].mean()) / act[m].mean() * 100
            rows.append({"origin": o.date(), "model": name, "week": k + 1, "err_pct": err, "wape_pct": wape})
        keep[(o, name)] = p
S = pd.DataFrame(rows)
S.to_csv(OUT / "backtest_weekly_errors.csv", index=False, encoding="utf-8-sig")

say(f"## 롤링 백테스트: 기준 시점 {len(ORIGINS)}개 ({ORIGINS[0].date()} ~ {ORIGINS[-1].date()}, 매주 목요일), 각 4주 예측")
summ = S.groupby("model").agg(주간오차_평균절대=("err_pct", lambda e: e.abs().mean()),
                              주간오차_90퍼센트=("err_pct", lambda e: e.abs().quantile(.9)),
                              치우침_평균=("err_pct", "mean"),
                              시간별_WAPE=("wape_pct", "mean")).round(1).sort_values("주간오차_평균절대")
say("\n[모델별 요약] 주간 평균 접속자 오차(%) — 작을수록 좋음 / 치우침: +면 실제보다 높게 예측\n" + summ.to_string())
byw = S.pivot_table(index="model", columns="week", values="err_pct", aggfunc=lambda e: e.abs().mean()).round(1)
say("\n[예측 주차별 평균 절대 오차(%)]\n" + byw.reindex(summ.index).to_string())
summ.to_csv(OUT / "model_summary.csv", encoding="utf-8-sig")
best = summ.index[0]
band = S[S.model == best].groupby("week")["err_pct"].apply(lambda e: e.abs().quantile(.9)).round(1)
say(f"\n최고 모델: {best}")
say("3단계 기준: 업데이트가 없어도 주간 평균이 이만큼은 어긋날 수 있음 (90퍼센트 구간, 주차별 %) → " +
    ", ".join(f"{k}주차 ±{v}" for k, v in band.items()))

# ------------------------------------------------------------------ 그래프 (그림 글자는 어느 PC에서나 보이도록 영어로)
EN = {"지난주 그대로": "Naive: last week", "최근 4주 중앙값": "Naive: 4-week median", "주간 패턴+추세": "Weekly pattern + trend",
      f"부스팅({GBM_NAME})": f"Boosting ({GBM_NAME})", "신경망(MLP)": "Neural net (MLP)"}
fig, ax = plt.subplots(1, 2, figsize=(14, 4.8))
for name in summ.index:
    ax[0].plot(byw.columns, byw.loc[name], marker="o", lw=2.2 if name == best else 1.2, label=EN[name])
ax[0].set_xticks([1, 2, 3, 4]); ax[0].set_xlabel("weeks ahead"); ax[0].set_ylabel("mean |error| of weekly CCU (%)")
ax[0].set_title("Forecast error by horizon (backtest, no-update period)"); ax[0].legend(fontsize=8)
for i, name in enumerate(summ.index):
    e = S.loc[S.model == name, "err_pct"]
    ax[1].boxplot(e, positions=[i], widths=0.6, showfliers=True)
ax[1].axhline(0, color="k", lw=0.8); ax[1].set_xticks(range(len(summ.index)))
ax[1].set_xticklabels([f"M{i+1}" for i in range(len(summ.index))]); ax[1].set_ylabel("weekly CCU error (%)")
ax[1].set_title("Weekly error distribution: " + " / ".join(f"M{i+1}={EN[n]}" for i, n in enumerate(summ.index)), fontsize=8)
fig.tight_layout(); fig.savefig(OUT / "01_backtest_error.png", dpi=120); plt.close(fig)

o = pd.Timestamp("2008-08-28")
fut = pd.date_range(o, periods=HORIZON, freq="h")
fig, a = plt.subplots(figsize=(15, 4.5))
act = y.reindex(fut)
a.plot(fut, act, color="k", lw=1, label="actual")
for name in list(summ.index)[:3]:
    a.plot(fut, keep[(o, name)].where(act.notna()), lw=1.1, label=EN[name])   # 수집 없는 시간(점검 등)은 그리지 않음
a.set_title(f"Example: forecast from {o.date()} (4 weeks ahead, no post-origin data used)"); a.legend(fontsize=8)
fig.tight_layout(); fig.savefig(OUT / "02_example_forecast.png", dpi=120); plt.close(fig)

(OUT / "summary.txt").write_text("\n".join(log), encoding="utf-8")
print(f"\n저장 완료: {OUT}")
