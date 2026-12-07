# -*- coding: utf-8 -*-
"""step5_prelull 합성 데이터 테스트 (pytest 없이 실행: python test_step5_prelull.py)"""
import numpy as np
import pandas as pd
from step5_prelull import prelull_effect, placebo_effects, converged, PLACEBO, LULL_START


def make_series():
    idx = pd.date_range("2008-01-01", "2008-12-20 23:00", freq="h")
    how = idx.dayofweek * 24 + idx.hour
    pattern = 0.6 * np.sin(2 * np.pi * (idx.hour - 6) / 24) + 0.15 * (idx.dayofweek >= 5)
    trend = 0.0008 * np.arange(len(idx)) / 24   # 완만한 상승 (일당 0.08%)
    ly = 8.0 + pattern + trend
    y = pd.Series(np.exp(ly), index=idx)
    y[(idx >= "2008-10-02") & (idx < "2008-11-18")] *= 0.67
    y[idx >= "2008-11-18"] *= 1.20
    return y


Y = make_series()
ORIGIN = pd.Timestamp("2008-11-18")


def test_known_jump():
    e = prelull_effect(Y, ORIGIN, LULL_START, 12, None)["w1-2"]
    assert abs(e - 20) <= 1, e


def test_lull_baseline_inflates():
    e = prelull_effect(Y, ORIGIN, ORIGIN, 12, None)["w1-2"]
    assert e > 30, e


def test_placebo_gap_and_cutoff():
    gap = pd.Timedelta(weeks=7)
    df = placebo_effects(Y, gap=gap, trend_weeks=12, dates=PLACEBO)
    assert len(df) > 0
    assert "fit_end" in df.columns and "event" in df.columns
    assert ((df["event"] - df["fit_end"]) == gap).all()
    assert (df["fit_end"] - pd.Timedelta(weeks=12) >= pd.Timestamp("2008-01-01")).all()
    assert df["event"].nunique() < len(PLACEBO)   # 앞쪽 날짜는 제외됨


def test_converged():
    assert converged(40, 12, 31, 10) is True
    assert converged(55, 12, 31, 10) is False


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f()
    print("OK")
