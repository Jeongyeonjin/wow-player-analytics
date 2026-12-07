# -*- coding: utf-8 -*-
"""
STEP 1. 동시접속(CCU) 시계열 만들기 + 수집 품질 점검

원본 데이터는 '수집 라운드'마다 그 순간 접속 중인 캐릭터를 훑어서 기록한 것이다.
 - 라운드 구분: 기록 시각 사이가 5분 넘게 비면 새 라운드 (한 라운드 안에서는 몇 초 간격으로 기록됨)
 - 동시접속(CCU) = 한 라운드에 보인 서로 다른 캐릭터 수
 - 수집 품질 지표 (CCU가 '진짜로' 변했는지, '덜 잡혀서' 변했는지 구분하려고)
    · 라운드 간격(분): 평소 약 10분. 길어지면 그 사이의 짧은 접속을 놓친다
    · 누락률: r번째와 r+2번째 라운드에는 보이는데 r+1번째에만 없는 비율 = 접속 중인데 못 잡은 비율
    · 하루 수집 시간: 라운드 간격의 합(한 간격은 최대 30분까지만 인정). 24시간보다 작으면 수집이 멈춘 시간이 있다
 - 결과: 라운드별 / 시간별 / 일별 CCU, 일별 수집 품질, 연간 그래프

실행: python step1_ccu.py   (archive 폴더의 wowah_data.csv 사용)
"""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
BASE = HERE.parent                        # archive 폴더
OUT = HERE / "step1"; OUT.mkdir(parents=True, exist_ok=True)
ROUND_GAP = np.timedelta64(5, "m")        # 이보다 길게 비면 새 라운드
MAX_GAP_H = 0.5                           # 수집 시간 계산 시 한 간격은 최대 30분까지만 인정

log = []
def say(m=""):
    print(m); log.append(str(m))

# ------------------------------------------------------------------ 1) 읽기
df = pd.read_csv(BASE / "wowah_data.csv", usecols=[0, 3, 6], skipinitialspace=True)
df.columns = ["char", "charclass", "timestamp"]
df["charclass"] = df["charclass"].astype("category")
df["timestamp"] = pd.to_datetime(df["timestamp"], format="%m/%d/%y %H:%M:%S")
n0 = len(df); df = df.drop_duplicates(["char", "timestamp"])
say(f"## 1. 원본 {n0:,}행 → 중복 제거 후 {len(df):,}행")

# ------------------------------------------------------------------ 2) 수집 라운드
ts = np.sort(df["timestamp"].unique())
rid = np.r_[0, np.cumsum(np.diff(ts) > ROUND_GAP)]
df["round"] = pd.Series(rid, index=ts).reindex(df["timestamp"]).values
R = df.groupby("round").agg(start=("timestamp", "min"), end=("timestamp", "max"), ccu=("char", "nunique"))
R["gap_min"] = (R["start"].shift(-1) - R["start"]).dt.total_seconds() / 60
R["sweep_min"] = (R["end"] - R["start"]).dt.total_seconds() / 60
say(f"\n## 2. 수집 라운드 {len(R):,}개")
say(f"라운드 간격(분) 중앙값 {R['gap_min'].median():.1f} / 90% {R['gap_min'].quantile(.9):.1f}"
    f" / 한 라운드 훑는 시간(분) 중앙값 {R['sweep_min'].median():.1f}")
say(f"라운드당 동시접속 평균 {R['ccu'].mean():.0f}명, 최대 {R['ccu'].max():,}명")

# ------------------------------------------------------------------ 3) 누락률: 접속 중인데 한 라운드만 빠진 경우
r = df[["char", "round"]].drop_duplicates().sort_values(["char", "round"])
d = r.groupby("char")["round"].diff()
pairs = r.loc[d == 1, "round"]                     # 연속으로 잡힌 경우 (뒤 라운드 기준)
holes = r.loc[d == 2, "round"] - 1                 # 가운데 라운드만 빠진 경우 (빠진 라운드 번호)
rday = R["start"].dt.normalize()
q = pd.DataFrame({"pairs": rday.reindex(pairs.values).value_counts(),
                  "holes": rday.reindex(holes.values).value_counts()}).fillna(0)
q["hole_rate"] = q["holes"] / (q["pairs"] + q["holes"])

# ------------------------------------------------------------------ 4) 시간별 / 일별
R["hour"] = R["start"].dt.floor("h")
H = R.groupby("hour").agg(ccu=("ccu", "mean"), rounds=("ccu", "size"))
H = H.reindex(pd.date_range("2008-01-01", "2008-12-31 23:00", freq="h"))   # 수집 없는 시간은 빈칸
R["day"] = R["start"].dt.normalize()
R["cov_h"] = (R["gap_min"] / 60).clip(upper=MAX_GAP_H).fillna(MAX_GAP_H)
D = R.groupby("day").agg(ccu_mean=("ccu", "mean"), ccu_peak=("ccu", "max"), rounds=("ccu", "size"),
                         cov_h=("cov_h", "sum"), gap_med=("gap_min", "median"),
                         max_gap_h=("gap_min", lambda s: s.max() / 60))
D = D.reindex(pd.date_range("2008-01-01", "2008-12-31", freq="D")).join(q["hole_rate"])
D["weekday"] = D.index.day_name().str[:3]
say(f"\n## 3. 시간 단위 {H['ccu'].notna().sum():,} / {len(H):,}시간에 수집 있음, 하루 통째로 빈 날 {int(D['ccu_mean'].isna().sum())}일")
say(f"하루 수집 20시간 미만인 날 {int((D['cov_h'] < 20).sum())}일")
say(f"누락률 평균 {q['hole_rate'].mean():.1%} (일별 최소 {q['hole_rate'].min():.1%}, 최대 {q['hole_rate'].max():.1%})")

# ------------------------------------------------------------------ 5) 이벤트: 데이터에서 직접 확인
dk = df.loc[df["charclass"] == "Death Knight", "timestamp"].min()
say(f"\n## 4. 이벤트 확인\n데스나이트 첫 등장(리치왕 출시 추정): {dk}")
long_maint = D.loc[D["max_gap_h"] >= 6, ["weekday", "max_gap_h"]].round(1)
say("하루 중 6시간 이상 수집이 멈춘 날 (점검·장애 후보):\n" + long_maint.to_string())

# ------------------------------------------------------------------ 6) 그래프
PATCH = {"2.4.0 (3/27)": "2008-03-27", "3.0.2 (10/23)": "2008-10-23", f"WotLK ({dk:%m/%d})": f"{dk:%Y-%m-%d}"}
MINOR = ["2008-04-03", "2008-05-15", "2008-07-17", "2008-11-06"]       # 그 밖의 패치 점검일(대만)
fig, ax = plt.subplots(3, 1, figsize=(15, 11), gridspec_kw={"height_ratios": [3, 1.6, 1.6]}, sharex=True)
ax[0].plot(D.index, D["ccu_peak"], color="#94a3b8", lw=1, label="daily peak CCU")
ax[0].plot(D.index, D["ccu_mean"], color="#1d4ed8", lw=1.6, label="daily mean CCU")
ax[0].axvspan(pd.Timestamp("2008-02-06"), pd.Timestamp("2008-02-11"), color="#fde68a", alpha=.6, label="Lunar New Year")
ax[0].axvspan(pd.Timestamp("2008-07-01"), pd.Timestamp("2008-08-31"), color="#dcfce7", alpha=.6, label="summer vacation")
for k, v in PATCH.items():
    for a in ax: a.axvline(pd.Timestamp(v), color="#dc2626", lw=1.2)
    ax[0].text(pd.Timestamp(v), ax[0].get_ylim()[1] * 0.97, " " + k, color="#dc2626", fontsize=9, va="top")
for v in MINOR:
    for a in ax: a.axvline(pd.Timestamp(v), color="#dc2626", lw=.6, ls=":")
ax[0].set_ylabel("characters online"); ax[0].legend(loc="upper left", fontsize=9); ax[0].set_title("WoWAH 2008 - concurrent users (CCU) and update dates")
ax[1].plot(D.index, D["hole_rate"] * 100, color="#ea580c", lw=1.2); ax[1].set_ylabel("missed while online (%)")
ax[2].plot(D.index, D["gap_med"], color="#7c3aed", lw=1.2, label="median round interval (min)")
ax[2].plot(D.index, D["cov_h"], color="#0f766e", lw=1, label="hours collected per day")
ax[2].legend(loc="upper left", fontsize=9)
fig.tight_layout(); fig.savefig(OUT / "01_ccu_year.png", dpi=120); plt.close(fig)

# 하루·주간 패턴 (1년치로도 충분히 반복되는 패턴)
Hp = H.dropna().copy(); Hp["dow"] = Hp.index.dayofweek; Hp["h"] = Hp.index.hour
prof = Hp.pivot_table(index="h", columns="dow", values="ccu", aggfunc="mean")
fig, a = plt.subplots(figsize=(10, 4.5))
for dow, name in enumerate(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]):
    a.plot(prof.index, prof[dow], lw=2 if dow >= 5 else 1.2, label=name)
a.set_xlabel("hour of day (server time)"); a.set_ylabel("mean CCU"); a.set_xticks(range(0, 24, 2))
a.set_title("Daily and weekly pattern"); a.legend(ncol=7, fontsize=8)
fig.tight_layout(); fig.savefig(OUT / "02_daily_weekly_pattern.png", dpi=120); plt.close(fig)

R.drop(columns=["hour", "day"]).to_csv(OUT / "rounds.csv", encoding="utf-8-sig")
H.to_csv(OUT / "hourly_ccu.csv", index_label="hour", encoding="utf-8-sig")
D.to_csv(OUT / "daily_ccu.csv", index_label="day", encoding="utf-8-sig")
(OUT / "summary.txt").write_text("\n".join(log), encoding="utf-8")
print(f"\n저장 완료: {OUT}")
