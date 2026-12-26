"""Classical additive decomposition: centered moving-average trend plus seasonal indices."""

from __future__ import annotations

import numpy as np

from forecastkit.types import FloatArray


class SeasonalDecomposition:
    """Split the series into trend, seasonal and remainder, then extrapolate the first two.

    The trend is a centered moving average over one season (handling the classic even-season
    case with a 2xm average), detrending gives one seasonal index per phase, and the
    deseasonalized series is fit with ordinary least squares to extrapolate the trend. With
    ``season=1`` there is no seasonal component and this reduces to an OLS trend line.
    """

    name = "seasonal_decompose"

    def __init__(self, season: int = 1) -> None:
        if season < 1:
            raise ValueError("season must be >= 1")
        self.season = season
        self._n = 0
        self._intercept = 0.0
        self._slope = 0.0
        self._seasonal: FloatArray = np.zeros(max(season, 1), dtype=np.float64)

    def _centered_moving_average(self, y: FloatArray) -> tuple[FloatArray, int]:
        m = self.season
        if m % 2 == 1:
            weights = np.full(m, 1.0 / m)
            trend = np.convolve(y, weights, mode="valid")
            start = m // 2
        else:
            simple = np.convolve(y, np.full(m, 1.0 / m), mode="valid")
            trend = (simple[:-1] + simple[1:]) / 2.0
            start = m // 2
        return trend, start

    def fit(self, y: FloatArray) -> None:
        m = self.season
        n = y.size
        if m == 1:
            if n < 2:
                raise ValueError("series too short to fit a trend")
            t = np.arange(n, dtype=np.float64)
            slope, intercept = np.polyfit(t, y, 1)
            self._intercept = float(intercept)
            self._slope = float(slope)
            self._seasonal = np.zeros(1, dtype=np.float64)
            self._n = n
            return
        if n < 2 * m:
            raise ValueError("series too short for decomposition with this season")
        trend_cma, start = self._centered_moving_average(y)
        end = start + trend_cma.size
        detrended = y[start:end] - trend_cma
        raw_seasonal = np.zeros(m, dtype=np.float64)
        for phase in range(m):
            idx = np.arange(start, end)
            mask = idx % m == phase
            raw_seasonal[phase] = float(np.mean(detrended[mask]))
        seasonal = raw_seasonal - raw_seasonal.mean()
        phases = np.arange(n) % m
        deseasonalized = y - seasonal[phases]
        t = np.arange(n, dtype=np.float64)
        slope, intercept = np.polyfit(t, deseasonalized, 1)
        self._intercept = float(intercept)
        self._slope = float(slope)
        self._seasonal = seasonal
        self._n = n

    def predict(self, horizon: int) -> FloatArray:
        if self._n == 0:
            raise RuntimeError("model is not fitted")
        m = self.season
        steps = np.arange(self._n, self._n + horizon, dtype=np.float64)
        trend_part = self._intercept + self._slope * steps
        if m > 1:
            phases = steps.astype(np.int64) % m
            trend_part = trend_part + self._seasonal[phases]
        return np.asarray(trend_part, dtype=np.float64)
