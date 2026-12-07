# -*- coding: utf-8 -*-
"""
STEP 3b. 블러드엘프 수집 실패 라운드를 찾아 빼고, 전체 종족 동시접속을 다시 만든다 (보정)

왜: 10/23(패치 3.0.2) 이후 일부 수집 라운드에서 블러드엘프(특히 70레벨 이상)가 통째로 0명으로 잡혔다.
    - '조금 덜 잡힘'이 아니라 '그 라운드만 통째로 빠짐' → 실패한 라운드를 빼면 남은 라운드는 정상 값
    - 10/29~11/5에는 라운드의 약 절반, 11월 중순~12월 중순에도 라운드의 5~10%가 실패
    - 빠진 사람 수를 추정해서 채우지 않는다 (가정이 들어가지 않는 보정)

실패 라운드 판정 (1년 전체에 같은 규칙)
    평소 비율 = 앞뒤 28일 라운드들의 '블러드엘프 ÷ 안정 3종족(오크·타우렌·트롤)' 중앙값
    ① 70레벨 이상 블러드엘프 비율이 평소의 5% 미만  (안정 3종족 70레벨 이상이 10명 이상인 라운드만 판정)
    ② 블러드엘프 전체 비율이 평소의 30% 미만         (안정 3종족이 20명 이상인 라운드만 판정)
    ①이나 ②면 실패 라운드. 사람이 적은 새벽 라운드는 비율이 흔들려서 판정하지 않고 그대로 둔다.

출력: step3/hourly_ccu_fixed.csv  (시간별: 전체 라운드 수, 남은 라운드 수, 보정 전·후 전체/블러드엘프/안정 3종족)
      step3/failed_rounds_weekly.csv, step3/fix_summary.txt, step3/05_failed_rounds.png
실행: python step3b_fix_rounds.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
OUT = HERE / "step3"; OUT.mkdir(parents=True, exist_ok=True)
STABLE = ["Orc", "Tauren", "Troll"]
HI_LEVEL = 70                       # 3.0.2~확장 전 만렙. 확장 후에도 대부분이 70레벨 이상이라 같은 기준 사용
REL_HI, REL_TOT = 0.05, 0.30        # 평소 대비 이 아래면 실패
MIN_S_HI, MIN_S = 10, 20            # 판정에 필요한 안정 3종족 최소 인원

log = []
def say(m=""):
    print(m); log.append(str(m))

# ------------------------------------------------------------------ 라운드별 종족·레벨 인원
df = pd.read_csv(HERE.parent / "wowah_data.csv", usecols=[0, 1, 2, 6], skipinitialspace=True)
df.columns = ["char", "level", "race", "timestamp"]
df["timestamp"] = pd.to_datetime(df["timestamp"], format="%m/%d/%y %H:%M:%S")
df = df.drop_duplicates(["char", "timestamp"])
ts = np.sort(df["timestamp"].unique())
rid = np.r_[0, np.cumsum(np.diff(ts) > np.timedelta64(5, "m"))]          # step1과 같은 라운드 정의
df["round"] = pd.Series(rid, index=ts).reindex(df["timestamp"]).values

be = df["race"] == "Blood Elf"; st = df["race"].isin(STABLE); hi = df["level"] >= HI_LEVEL
cnt = lambda m: df[m].groupby("round")["char"].nunique()
R = pd.DataFrame({"start": df.groupby("round")["timestamp"].min(), "all": df.groupby("round")["char"].nunique()})
for name, m in {"BE": be, "BE_hi": be & hi, "S": st, "S_hi": st & hi}.items():
    R[name] = cnt(m).reindex(R.index, fill_value=0)

# ------------------------------------------------------------------ 평소 비율(앞뒤 28일 중앙값)과 실패 판정
J = R.set_index("start")
r_hi = (J["BE_hi"] / J["S_hi"]).where(J["S_hi"] >= MIN_S_HI)
r_tot = (J["BE"] / J["S"]).where(J["S"] >= MIN_S)
base_hi = r_hi.rolling("28D", center=True, min_periods=200).median()
base_tot = r_tot.rolling("28D", center=True, min_periods=200).median()
fail = ((r_hi / base_hi) < REL_HI) | ((r_tot / base_tot) < REL_TOT)
R["failed"] = fail.values
R["judged"] = (r_hi.notna() | r_tot.notna()).values

# ------------------------------------------------------------------ 시간별 동시접속 (보정 전: 모든 라운드 / 보정 후: 실패 라운드 제외)
R["hour"] = R["start"].dt.floor("h")
R["stable3"] = R["S"]; R["BloodElf"] = R["BE"]
cols = ["all", "BloodElf", "stable3"]
H0 = R.groupby("hour")[cols].mean()
H1 = R[~R["failed"]].groupby("hour")[cols].mean().add_suffix("_fixed")
H = pd.concat([R.groupby("hour").size().rename("rounds"), R[~R["failed"]].groupby("hour").size().rename("rounds_kept"),
               R.groupby("hour")["failed"].sum().rename("rounds_failed"), H0, H1], axis=1)
H = H.reindex(pd.date_range("2008-01-01", "2008-12-31 23:00", freq="h"))
H[["rounds", "rounds_kept", "rounds_failed"]] = H[["rounds", "rounds_kept", "rounds_failed"]].fillna(0).astype(int)
H.to_csv(OUT / "hourly_ccu_fixed.csv", index_label="hour", encoding="utf-8-sig")

# ------------------------------------------------------------------ 확인
say("## 블러드엘프 수집 실패 라운드 판정 결과")
say(f"전체 라운드 {len(R):,}개 중 판정 가능 {R['judged'].sum():,}개 (새벽 등 인원이 적은 라운드는 판정하지 않음)")
say(f"실패 라운드 {R['failed'].sum():,}개 ({R['failed'].mean()*100:.1f}%)")
P = {"평소 1/1~10/22": ("2008-01-01", "2008-10-23"), "3.0.2~3.0.3 10/23~11/5": ("2008-10-23", "2008-11-06"),
     "3.0.3~확장 전 11/6~11/17": ("2008-11-06", "2008-11-18"), "확장 후 11/18~12/31": ("2008-11-18", "2009-01-01")}
rows = []
for nm, (a, b) in P.items():
    w = (R["start"] >= a) & (R["start"] < b) & R["judged"]
    rows.append({"기간": nm, "판정 라운드": int(w.sum()), "실패(%)": round(R.loc[w, "failed"].mean() * 100, 1)})
say(pd.DataFrame(rows).to_string(index=False))

Wf = R[R["judged"]].set_index("start")["failed"].resample("W-WED").mean().mul(100).round(1).rename("실패 라운드(%)")
Wf.to_csv(OUT / "failed_rounds_weekly.csv", encoding="utf-8-sig")
say("\n주별 실패 라운드 비율 (2% 이상인 주만, %)"); say(Wf[Wf >= 2].to_string())

# 실패 라운드에서 안정 3종족은 정상이었나 (같은 시간대의 정상 라운드와 비교) → 블러드엘프만 빠졌는지
g = R[R["judged"]].groupby("hour")
mix = g.filter(lambda x: x["failed"].any() and (~x["failed"]).any())
cmp_ = mix.groupby(["hour", "failed"])[["stable3", "all"]].mean().unstack()
ratio_s = (cmp_[("stable3", True)] / cmp_[("stable3", False)]).median()
say(f"\n같은 시간대 비교: 실패 라운드의 안정 3종족 인원 = 정상 라운드의 {ratio_s:.2f}배 (1이면 블러드엘프만 빠진 것)")

# 보정 후 블러드엘프 비율이 평소로 돌아왔나 + 전체 동시접속이 얼마나 바뀌었나
ok = H["rounds"] >= 3
D = pd.DataFrame({"BE비율_보정전": (H["BloodElf"] / H["stable3"]).where(ok),
                  "BE비율_보정후": (H["BloodElf_fixed"] / H["stable3_fixed"]).where(ok & (H["rounds_kept"] >= 2)),
                  "전체_변화(%)": ((H["all_fixed"] / H["all"] - 1) * 100).where(ok & (H["rounds_kept"] >= 2))})
Dw = D.resample("W-WED").mean().round(2)
say("\n주별 블러드엘프 ÷ 안정 3종족 (평소 0.9~1.0) 과 보정으로 전체 동시접속이 늘어난 정도")
say(Dw.loc["2008-09-24":"2008-12-31"].to_string())
nan_h = (ok & (H["rounds_kept"] < 2)).sum()
say(f"\n보정 후 남은 라운드가 2개 미만이라 비게 되는 시간: {nan_h}시간 (대부분 10/29~11/5)")

# ------------------------------------------------------------------ 그래프
fig, ax = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
ax[0].bar(Wf.index, Wf.values, width=5, color="#dc2626")
ax[0].set_ylabel("failed rounds (%)"); ax[0].set_title("Rounds where Blood Elves were not collected (weekly share)")
Dd = D[["BE비율_보정전", "BE비율_보정후"]].resample("D").mean()
ax[1].plot(Dd.index, Dd["BE비율_보정전"], color="#9ca3af", lw=1, label="before fix (all rounds)")
ax[1].plot(Dd.index, Dd["BE비율_보정후"], color="#2563eb", lw=1.2, label="after fix (failed rounds removed)")
ax[1].set_ylabel("Blood Elf / stable 3 races"); ax[1].set_ylim(0, 1.5); ax[1].legend(fontsize=8)
ax[1].set_title("Daily race ratio: should stay near 0.9-1.0")
for x, t in [("2008-03-27", "2.4.0"), ("2008-10-23", "3.0.2"), ("2008-11-06", "3.0.3"), ("2008-11-18", "WotLK")]:
    for a in ax:
        a.axvline(pd.Timestamp(x), color="k", lw=.8, ls=":")
    ax[0].text(pd.Timestamp(x), ax[0].get_ylim()[1] * .95, " " + t, fontsize=8, va="top")
fig.tight_layout(); fig.savefig(OUT / "05_failed_rounds.png", dpi=120); plt.close(fig)

(OUT / "fix_summary.txt").write_text("\n".join(log), encoding="utf-8")
print(f"\n저장 완료: {OUT / 'hourly_ccu_fixed.csv'}")
