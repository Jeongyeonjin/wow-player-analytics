# -*- coding: utf-8 -*-
"""
STEP 3 준비. 종족별 시간 단위 동시접속 만들기 (step1과 같은 라운드 정의)

왜: 10/23(패치 3.0.2) 이후 블러드엘프·언데드의 수집 누락이 늘었다.
    결론이 수집 문제에 흔들리지 않는지 보려고, 누락률이 1년 내내 안정적이던
    오크·타우렌·트롤 세 종족만으로도 같은 평가를 돌릴 수 있게 종족별 시계열을 만든다.
출력: step3/hourly_ccu_by_race.csv  (시간, 라운드 수, 전체, 종족별, 안정 3종족 합)
실행: python step3_prep_race.py
"""
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "step3"; OUT.mkdir(parents=True, exist_ok=True)
STABLE = ["Orc", "Tauren", "Troll"]

df = pd.read_csv(HERE.parent / "wowah_data.csv", usecols=[0, 2, 6], skipinitialspace=True)
df.columns = ["char", "race", "timestamp"]
df["race"] = df["race"].astype("category")
df["timestamp"] = pd.to_datetime(df["timestamp"], format="%m/%d/%y %H:%M:%S")
df = df.drop_duplicates(["char", "timestamp"])

ts = np.sort(df["timestamp"].unique())
rid = np.r_[0, np.cumsum(np.diff(ts) > np.timedelta64(5, "m"))]
df["round"] = pd.Series(rid, index=ts).reindex(df["timestamp"]).values
start = df.groupby("round")["timestamp"].min()

per_round = df.groupby(["round", "race"], observed=True)["char"].nunique().unstack(fill_value=0)
per_round.columns = [c.replace(" ", "") for c in per_round.columns]
per_round["all"] = df.groupby("round")["char"].nunique()
per_round["stable3"] = per_round[STABLE].sum(axis=1)
per_round["hour"] = start.dt.floor("h")

H = per_round.groupby("hour").mean()
H.insert(0, "rounds", per_round.groupby("hour").size())
H = H.reindex(pd.date_range("2008-01-01", "2008-12-31 23:00", freq="h"))
H.to_csv(OUT / "hourly_ccu_by_race.csv", index_label="hour", encoding="utf-8-sig")
share = per_round[["BloodElf", "Undead", "Orc", "Tauren", "Troll"]].sum() / per_round["all"].sum()
print("종족별 비중:", (share * 100).round(1).to_dict())
print("안정 3종족 라운드당 평균:", round(per_round["stable3"].mean(), 1), "/ 전체:", round(per_round["all"].mean(), 1))
print("저장:", OUT / "hourly_ccu_by_race.csv")
