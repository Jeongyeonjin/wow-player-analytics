# -*- coding: utf-8 -*-
"""동시접속 '업데이트가 없었다면' 예측 모델 (step2에서 고른 두 모델을 step3에서 쓰기 위해 함수로 분리)

모든 모델은 기준 시점까지의 값만 보고 미래 시간 전체를 한 번에 예측한다 (로그 스케일 입력·출력).
 - trend_profile : 최근 N주로 '요일×시각 패턴(168칸) + 직선 추세'를 회귀로 맞춰 연장  ← 주 모델 (설명 가능)
 - mlp           : 직전 4주(672시간) → 다음 4주를 한 번에 내놓는 다층 퍼셉트론        ← 확인용
"""
import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor

WEEK = 168
HORIZON = 672


def how_of(idx):
    """주 안의 몇 번째 시간인지 (월 0시 = 0 ... 일 23시 = 167)"""
    return idx.dayofweek * 24 + idx.hour


def fill(s):
    """빈 시간을 앞선 주의 같은 요일·시각 값으로 채움 (모델 입력용, 채점에는 쓰지 않음)"""
    h = pd.Series(how_of(s.index), index=s.index)
    f = s.copy()
    for k in range(1, 5):
        f = f.fillna(s.shift(WEEK * k))
    f = f.fillna(h.map(s.groupby(h).median()))
    return f.interpolate(limit_direction="both")   # 매주 목요일 오전 정기점검처럼 늘 비는 시간


def trend_profile(hist, fut, trend_weeks=8, exclude=None):
    """hist: 기준 시점 이전 로그 값(빈칸 허용), fut: 미래 시각 → 미래 로그 예측
    exclude: 학습에서 뺄 기간 [(시작, 끝), ...] (예: 춘절)"""
    h = hist.iloc[-WEEK * trend_weeks:].copy()
    if exclude:
        for a, b in exclude:
            h[(h.index >= a) & (h.index < b)] = np.nan
    obs = h.notna().values
    t0 = h.index[0]

    def X(idx):
        D = np.zeros((len(idx), WEEK)); D[np.arange(len(idx)), how_of(idx)] = 1
        t = ((idx - t0) / pd.Timedelta(hours=WEEK)).values.astype(float)
        return np.column_stack([D, t])

    beta, *_ = np.linalg.lstsq(X(h.index)[obs], h.values[obs], rcond=None)
    pred = X(fut) @ beta
    seen = np.zeros(WEEK, bool); seen[how_of(h.index[obs])] = True
    pred[~seen[how_of(fut)]] = np.nan          # 학습 기간에 한 번도 관측 안 된 요일·시각(정기점검)은 예측하지 않음
    return pred


def mlp(hist, fut, stride=6, seed=0):
    f = fill(hist).values
    Xs, Ys = [], []
    for i in range(HORIZON, len(f) - HORIZON + 1, stride):
        x = f[i - HORIZON:i]; c = x.mean()
        Xs.append(x - c); Ys.append(f[i:i + HORIZON] - c)
    net = MLPRegressor(hidden_layer_sizes=(128,), alpha=1e-2, early_stopping=True, validation_fraction=0.15,
                       max_iter=400, random_state=seed)
    net.fit(np.array(Xs), np.array(Ys))
    x = f[-HORIZON:]; c = x.mean()
    out = net.predict((x - c)[None, :])[0] + c
    return out[:len(fut)]
