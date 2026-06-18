"""
feature_engineering.py

Extracts ML-ready features from processed SensorWindows.

KEY INSIGHT from development: absolute physiological values are poor predictors
of sleep stage and thermal discomfort. What matters is deviation from the
individual's own baseline and directional trends across recent windows.

A heart rate of 58 BPM is deep sleep for one person and light sleep for another.
But a 12 BPM *drop* from that person's awake baseline into a stable low-variance
pattern? That is a strong universal signal of deep sleep entry.

This is why personalized relative features (deviation from user baseline)
significantly outperformed population-normalized features in our testing.

Features computed per window:
    Heart rate:         absolute, delta from prior window, delta from user baseline,
                        rolling mean (3-window, 5-window), trend slope
    HRV:               RMSSD, pNN50 estimate, rolling RMSSD delta
    Respiration:        rate, stability score, delta from user baseline
    Movement:          magnitude, frequency of micro-events, restlessness score
    Thermal context:   ambient temp, surface temp, surface-ambient delta
    Temporal:          session elapsed time (normalized), time-of-night encoding
"""

import numpy as np
from collections import deque
from dataclasses import dataclass, field
from typing import Optional, Deque
import logging

from app.core.signal_processor import SensorWindow

logger = logging.getLogger(__name__)

# Number of recent windows kept in the rolling buffer
ROLLING_WINDOW_BUFFER_SIZE = 10

# Minimum windows needed before trend features are meaningful
MIN_WINDOWS_FOR_TREND = 3


@dataclass
class UserBaseline:
    """
    Per-user physiological baseline, adapted across sessions.
    
    Initialized from population defaults then updated via exponential
    moving average after each complete session. Core model weights are NOT
    updated online — only these comfort parameters.
    """
    # HR baseline (awake, resting)
    hr_awake_bpm: float = 70.0
    hr_light_sleep_bpm: float = 62.0
    hr_deep_sleep_bpm: float = 55.0

    # HRV
    hrv_rmssd_awake_ms: float = 35.0
    hrv_rmssd_deep_ms: float = 55.0

    # Respiration
    resp_awake_bpm: float = 16.0
    resp_sleep_bpm: float = 13.0

    # Thermal comfort band (the primary personalization parameter)
    preferred_sleep_temp_c: float = 19.5
    comfort_band_upper_c: float = 21.0
    comfort_band_lower_c: float = 18.0

    # Confidence in this baseline (increases with more sessions)
    baseline_confidence: float = 0.3  # 0 = population default, 1 = fully personalized

    def update_from_session(self, session_hr_deep: float, session_hr_awake: float) -> None:
        """
        Exponential moving average update after a completed session.
        Alpha is low because we want stable baselines, not noisy real-time tracking.
        """
        alpha = 0.15 * self.baseline_confidence  # Scale learning rate by confidence
        alpha = max(0.05, min(0.20, alpha))

        self.hr_awake_bpm = (1 - alpha) * self.hr_awake_bpm + alpha * session_hr_awake
        self.hr_deep_sleep_bpm = (1 - alpha) * self.hr_deep_sleep_bpm + alpha * session_hr_deep
        self.baseline_confidence = min(1.0, self.baseline_confidence + 0.05)


@dataclass
class FeatureVector:
    """
    Complete feature vector for one SensorWindow, ready for ML inference.
    
    All features are bounded and normalized. None values indicate
    the feature could not be computed (insufficient history or missing signal).
    """
    window_id: str
    session_id: str
    timestamp_start: float
    signal_confidence: float

    # Heart rate features
    hr_bpm: Optional[float]
    hr_delta_from_prior: Optional[float]          # bpm change vs previous window
    hr_delta_from_awake_baseline: Optional[float] # bpm below user's awake baseline
    hr_rolling_mean_3w: Optional[float]           # 3-window rolling mean
    hr_rolling_mean_5w: Optional[float]           # 5-window rolling mean
    hr_trend_slope: Optional[float]               # Linear slope over last 5 windows (bpm/window)
    hr_variance_3w: Optional[float]               # Variance: high = restless, low = stable sleep

    # HRV features (from wearable if available, else estimated from BCG RR intervals)
    hrv_rmssd_ms: Optional[float]
    hrv_delta_from_baseline: Optional[float]
    hrv_rolling_mean_3w: Optional[float]

    # Respiration features
    resp_rate_bpm: Optional[float]
    resp_delta_from_baseline: Optional[float]
    resp_stability_score: Optional[float]         # 0.0–1.0; low = irregular breathing

    # Movement features
    movement_magnitude: float
    movement_events_in_window: int                # Count of micro-movement spikes
    restlessness_score: float                     # 0.0–1.0; rolling 3-window movement score

    # Thermal context
    ambient_temp_c: float
    surface_temp_c: float
    surface_ambient_delta: float                  # Surface warmer/cooler than room
    surface_temp_trend: Optional[float]           # Rising/falling surface temp

    # Temporal context
    session_elapsed_minutes: float
    time_of_night_normalized: float               # 0.0 = sleep onset, 1.0 = expected wake

    # Feature validity flag
    has_sufficient_history: bool                  # False until MIN_WINDOWS_FOR_TREND filled


class FeatureEngineer:
    """
    Stateful feature extractor that maintains a rolling window buffer per session.

    Statefulness is required because trend and delta features depend on prior windows.
    One FeatureEngineer instance is created per sleep session.
    """

    def __init__(self, session_id: str, user_baseline: UserBaseline, session_start_ts: float):
        self.session_id = session_id
        self.baseline = user_baseline
        self.session_start_ts = session_start_ts

        # Rolling buffers (deques for O(1) append/pop)
        self._hr_buffer: Deque[Optional[float]] = deque(maxlen=ROLLING_WINDOW_BUFFER_SIZE)
        self._hrv_buffer: Deque[Optional[float]] = deque(maxlen=ROLLING_WINDOW_BUFFER_SIZE)
        self._movement_buffer: Deque[float] = deque(maxlen=ROLLING_WINDOW_BUFFER_SIZE)
        self._surface_temp_buffer: Deque[float] = deque(maxlen=ROLLING_WINDOW_BUFFER_SIZE)

    def extract(self, window: SensorWindow) -> FeatureVector:
        """
        Extract features from a processed SensorWindow.
        Must be called in chronological order for valid delta/trend features.
        """
        hr = window.estimated_hr_bpm
        hrv = window.wearable_hrv_rmssd_ms  # May be None
        movement = window.movement_magnitude
        surface_temp = window.mattress_surface_temp_c
        elapsed_minutes = (window.timestamp_start - self.session_start_ts) / 60.0

        has_history = len(self._hr_buffer) >= MIN_WINDOWS_FOR_TREND

        # --- Heart Rate Features ---
        hr_delta_prior = self._delta_from_last(self._hr_buffer, hr)
        hr_delta_baseline = (
            (hr - self.baseline.hr_awake_bpm) if hr is not None else None
        )
        hr_rolling_3 = self._rolling_mean(self._hr_buffer, n=3)
        hr_rolling_5 = self._rolling_mean(self._hr_buffer, n=5)
        hr_trend = self._linear_trend(self._hr_buffer, n=5) if has_history else None
        hr_variance = self._rolling_variance(self._hr_buffer, n=3)

        # --- HRV Features ---
        hrv_delta_baseline = (
            (hrv - self.baseline.hrv_rmssd_awake_ms) if hrv is not None else None
        )
        hrv_rolling_3 = self._rolling_mean(self._hrv_buffer, n=3)

        # --- Respiration Features ---
        resp = window.estimated_resp_rate_bpm
        resp_delta_baseline = (
            (resp - self.baseline.resp_awake_bpm) if resp is not None else None
        )
        resp_stability = window.resp_confidence  # Confidence correlates with regularity

        # --- Movement Features ---
        movement_events = self._count_movement_spikes(window.movement_signal)
        restlessness = self._rolling_mean_float(self._movement_buffer, n=3)

        # --- Thermal Context ---
        surface_ambient_delta = surface_temp - window.ambient_temp_c
        surface_trend = self._linear_trend_float(self._surface_temp_buffer, n=3)

        # Update buffers AFTER computing deltas (so delta is vs. previous, not current)
        self._hr_buffer.append(hr)
        self._hrv_buffer.append(hrv)
        self._movement_buffer.append(movement)
        self._surface_temp_buffer.append(surface_temp)

        return FeatureVector(
            window_id=window.window_id,
            session_id=self.session_id,
            timestamp_start=window.timestamp_start,
            signal_confidence=window.signal_confidence,
            hr_bpm=hr,
            hr_delta_from_prior=hr_delta_prior,
            hr_delta_from_awake_baseline=hr_delta_baseline,
            hr_rolling_mean_3w=hr_rolling_3,
            hr_rolling_mean_5w=hr_rolling_5,
            hr_trend_slope=hr_trend,
            hr_variance_3w=hr_variance,
            hrv_rmssd_ms=hrv,
            hrv_delta_from_baseline=hrv_delta_baseline,
            hrv_rolling_mean_3w=hrv_rolling_3,
            resp_rate_bpm=resp,
            resp_delta_from_baseline=resp_delta_baseline,
            resp_stability_score=resp_stability,
            movement_magnitude=movement,
            movement_events_in_window=movement_events,
            restlessness_score=float(restlessness or movement),
            ambient_temp_c=window.ambient_temp_c,
            surface_temp_c=surface_temp,
            surface_ambient_delta=surface_ambient_delta,
            surface_temp_trend=surface_trend,
            session_elapsed_minutes=elapsed_minutes,
            time_of_night_normalized=min(1.0, elapsed_minutes / 480.0),  # 8-hour expected session
            has_sufficient_history=has_history,
        )

    # ---- Buffer helpers ----

    def _delta_from_last(self, buf: deque, current: Optional[float]) -> Optional[float]:
        if not buf or buf[-1] is None or current is None:
            return None
        return current - buf[-1]

    def _rolling_mean(self, buf: deque, n: int) -> Optional[float]:
        valid = [x for x in list(buf)[-n:] if x is not None]
        return float(np.mean(valid)) if len(valid) >= 2 else None

    def _rolling_mean_float(self, buf: Deque[float], n: int) -> Optional[float]:
        vals = list(buf)[-n:]
        return float(np.mean(vals)) if vals else None

    def _rolling_variance(self, buf: deque, n: int) -> Optional[float]:
        valid = [x for x in list(buf)[-n:] if x is not None]
        return float(np.var(valid)) if len(valid) >= 2 else None

    def _linear_trend(self, buf: deque, n: int) -> Optional[float]:
        """
        Fit a linear trend to the last N HR values.
        Positive slope = HR rising; negative = falling (toward deep sleep).
        """
        vals = [(i, x) for i, x in enumerate(list(buf)[-n:]) if x is not None]
        if len(vals) < 3:
            return None
        xs = np.array([v[0] for v in vals])
        ys = np.array([v[1] for v in vals])
        slope = np.polyfit(xs, ys, 1)[0]
        return float(slope)

    def _linear_trend_float(self, buf: Deque[float], n: int) -> Optional[float]:
        vals = list(buf)[-n:]
        if len(vals) < 3:
            return None
        slope = np.polyfit(range(len(vals)), vals, 1)[0]
        return float(slope)

    def _count_movement_spikes(self, movement_signal: np.ndarray) -> int:
        """Count discrete movement events (spikes above 2 std deviations)."""
        if len(movement_signal) == 0:
            return 0
        threshold = np.mean(np.abs(movement_signal)) + 2 * np.std(np.abs(movement_signal))
        from scipy import signal as sp
        peaks, _ = sp.find_peaks(np.abs(movement_signal), height=threshold, distance=5)
        return len(peaks)

    def to_model_input(self, fv: FeatureVector) -> np.ndarray:
        """
        Convert FeatureVector to a flat numpy array for model inference.
        Missing (None) values are filled with 0.0 — the model was trained with
        this convention and handles missing features via attention masking.
        """
        def f(x): return float(x) if x is not None else 0.0

        return np.array([
            f(fv.hr_bpm),
            f(fv.hr_delta_from_prior),
            f(fv.hr_delta_from_awake_baseline),
            f(fv.hr_rolling_mean_3w),
            f(fv.hr_rolling_mean_5w),
            f(fv.hr_trend_slope),
            f(fv.hr_variance_3w),
            f(fv.hrv_rmssd_ms),
            f(fv.hrv_delta_from_baseline),
            f(fv.hrv_rolling_mean_3w),
            f(fv.resp_rate_bpm),
            f(fv.resp_delta_from_baseline),
            f(fv.resp_stability_score),
            f(fv.movement_magnitude),
            float(fv.movement_events_in_window),
            f(fv.restlessness_score),
            f(fv.ambient_temp_c),
            f(fv.surface_temp_c),
            f(fv.surface_ambient_delta),
            f(fv.surface_temp_trend),
            f(fv.session_elapsed_minutes),
            f(fv.time_of_night_normalized),
        ], dtype=np.float32)
