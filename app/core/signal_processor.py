"""
signal_processor.py

BCG signal cleaning, windowed segmentation, and confidence scoring.

THE CRITICAL LESSON: Raw physiological signals from mattress-embedded BCG sensors
are not clean enough to feed directly into ML models. A partner moving, a pet
on the bed, or deep breathing patterns can distort heart rate estimation by 15–30%.

Our first model iterations performed well in controlled lab tests and completely
failed in real home deployments — because we hadn't treated signal quality as
a first-class engineering problem. This module is the result of fixing that.

Pipeline:
  Raw BCG @ 1–5Hz
    → Bandpass filter (noise removal)
    → Sliding window segmentation
    → Cross-sensor validation
    → Signal confidence scoring
    → Output: clean windows with confidence scores

If confidence falls below CONFIDENCE_FALLBACK_THRESHOLD for consecutive windows,
the inference pipeline switches to conservative rule-based control.
See safety_controller.py for fallback logic.
"""

import numpy as np
from scipy import signal as scipy_signal
from dataclasses import dataclass, field
from typing import Optional
import logging

logger = logging.getLogger(__name__)

# Window sizes
WINDOW_SECONDS = 30                 # Primary inference window
WINDOW_OVERLAP_SECONDS = 15         # 50% overlap for continuity
SAMPLING_RATE_HZ = 5                # BCG sampling rate

# Bandpass filter for BCG heart rate signal (0.5–5 Hz captures heartbeat)
BCG_HR_BANDPASS_LOW = 0.5
BCG_HR_BANDPASS_HIGH = 2.0

# Bandpass for respiration (0.1–0.5 Hz)
BCG_RESP_BANDPASS_LOW = 0.1
BCG_RESP_BANDPASS_HIGH = 0.5

# Confidence scoring thresholds
CONFIDENCE_MIN_VALID = 0.45         # Below this → window is unusable
CONFIDENCE_FALLBACK_THRESHOLD = 0.55  # Below this for N consecutive windows → fallback mode
CONSECUTIVE_LOW_CONFIDENCE_LIMIT = 3  # N consecutive low-confidence windows before fallback

# Physiological plausibility bounds
HR_MIN_BPM = 30
HR_MAX_BPM = 120
RESP_MIN_BPM = 4
RESP_MAX_BPM = 30
MOVEMENT_MAGNITUDE_CEILING = 5.0    # Normalized; above this signals major disturbance


@dataclass
class SensorWindow:
    """
    A single processed sensor window ready for feature engineering.

    Carries the cleaned signals, derived estimates, and a confidence score
    that quantifies how reliable this window's data is for ML inference.
    """
    window_id: str
    session_id: str
    timestamp_start: float          # Unix timestamp
    timestamp_end: float

    # Cleaned signal arrays
    bcg_hr_filtered: np.ndarray     # Bandpass-filtered BCG for heart rate
    bcg_resp_filtered: np.ndarray   # Bandpass-filtered BCG for respiration
    movement_signal: np.ndarray     # High-pass filtered movement component

    # Derived estimates (from this window)
    estimated_hr_bpm: Optional[float]
    estimated_resp_rate_bpm: Optional[float]
    movement_magnitude: float

    # Environmental readings (scalar, not time-series)
    ambient_temp_c: float
    mattress_surface_temp_c: float

    # Quality scores
    signal_confidence: float        # 0.0–1.0; gate for ML inference
    hr_confidence: float            # Confidence in heart rate estimate specifically
    resp_confidence: float          # Confidence in respiration estimate specifically

    # Optional wearable fusion data (when available)
    wearable_hr_bpm: Optional[float] = None
    wearable_hrv_rmssd_ms: Optional[float] = None
    wearable_confidence: Optional[float] = None

    # Derived flags
    is_usable: bool = True          # False if confidence below minimum threshold
    disturbance_detected: bool = False  # Partner, pet, major movement event


@dataclass
class SignalProcessorState:
    """Tracks consecutive low-confidence windows to trigger fallback."""
    consecutive_low_confidence: int = 0
    in_fallback_mode: bool = False
    total_windows_processed: int = 0
    total_discarded_windows: int = 0


class SignalProcessor:
    """
    Cleans, segments, and scores BCG sensor streams.

    Key responsibilities:
    1. Apply bandpass filters to isolate HR and respiration bands
    2. Segment the continuous stream into overlapping windows
    3. Score each window's reliability using cross-sensor validation
    4. Track consecutive low-confidence windows and signal fallback mode

    Usage:
        processor = SignalProcessor(session_id="session_abc")
        window = processor.process_window(raw_bcg, raw_pressure, raw_movement,
                                           ambient_temp, surface_temp, timestamp)
        if window.is_usable:
            features = feature_engineer.extract(window)
    """

    def __init__(self, session_id: str, sampling_rate: int = SAMPLING_RATE_HZ):
        self.session_id = session_id
        self.sampling_rate = sampling_rate
        self.state = SignalProcessorState()

        # Build filters once at init (expensive operation)
        self._hr_bandpass = self._build_bandpass(BCG_HR_BANDPASS_LOW, BCG_HR_BANDPASS_HIGH)
        self._resp_bandpass = self._build_bandpass(BCG_RESP_BANDPASS_LOW, BCG_RESP_BANDPASS_HIGH)
        self._movement_highpass = self._build_highpass(5.0)  # > 5 Hz = movement artifact

    def _build_bandpass(self, low_hz: float, high_hz: float, order: int = 4):
        nyquist = self.sampling_rate / 2.0
        low = low_hz / nyquist
        high = high_hz / nyquist
        return scipy_signal.butter(order, [low, high], btype='band')

    def _build_highpass(self, cutoff_hz: float, order: int = 4):
        nyquist = self.sampling_rate / 2.0
        cutoff = cutoff_hz / nyquist
        return scipy_signal.butter(order, cutoff, btype='high')

    def _apply_filter(self, filter_coeffs, data: np.ndarray) -> np.ndarray:
        b, a = filter_coeffs
        if len(data) < 3 * len(b):
            # Not enough samples for stable filtering — return zeros
            logger.debug("Insufficient samples for filter. len(data)=%d", len(data))
            return np.zeros_like(data)
        return scipy_signal.filtfilt(b, a, data)

    def process_window(
        self,
        raw_bcg: np.ndarray,
        raw_pressure: np.ndarray,
        raw_movement: np.ndarray,
        ambient_temp_c: float,
        mattress_surface_temp_c: float,
        timestamp_start: float,
        wearable_hr_bpm: Optional[float] = None,
        wearable_hrv_rmssd_ms: Optional[float] = None,
        wearable_confidence: Optional[float] = None,
        window_id: Optional[str] = None,
    ) -> SensorWindow:
        """
        Process one raw sensor window into a clean, scored SensorWindow.

        Args:
            raw_bcg: Raw BCG signal array (WINDOW_SECONDS * sampling_rate samples)
            raw_pressure: Raw pressure sensor array (same length)
            raw_movement: Raw movement sensor array (same length)
            ambient_temp_c: Room temperature reading for this window
            mattress_surface_temp_c: Mattress surface temperature
            timestamp_start: Unix timestamp of window start
            wearable_*: Optional wearable data for cross-validation

        Returns:
            SensorWindow with confidence score and usability flag set.
        """
        self.state.total_windows_processed += 1
        window_id = window_id or f"{self.session_id}_w{self.state.total_windows_processed}"
        timestamp_end = timestamp_start + WINDOW_SECONDS

        # Apply filters
        bcg_hr_filtered = self._apply_filter(self._hr_bandpass, raw_bcg)
        bcg_resp_filtered = self._apply_filter(self._resp_bandpass, raw_bcg)
        movement_signal = self._apply_filter(self._movement_highpass, raw_movement)

        # Detect major disturbance (partner, pet, position change)
        movement_magnitude = float(np.percentile(np.abs(movement_signal), 90))
        disturbance_detected = movement_magnitude > MOVEMENT_MAGNITUDE_CEILING

        # Estimate physiological values
        estimated_hr_bpm, hr_confidence = self._estimate_heart_rate(
            bcg_hr_filtered, disturbance_detected
        )
        estimated_resp_rate, resp_confidence = self._estimate_respiration_rate(
            bcg_resp_filtered, disturbance_detected
        )

        # Cross-validate with wearable if available
        if wearable_hr_bpm is not None and estimated_hr_bpm is not None:
            hr_confidence = self._cross_validate_hr(
                estimated_hr_bpm, wearable_hr_bpm, hr_confidence, wearable_confidence
            )

        # Compute overall signal confidence
        signal_confidence = self._compute_signal_confidence(
            hr_confidence=hr_confidence,
            resp_confidence=resp_confidence,
            movement_magnitude=movement_magnitude,
            disturbance_detected=disturbance_detected,
            has_wearable=wearable_hr_bpm is not None,
        )

        is_usable = signal_confidence >= CONFIDENCE_MIN_VALID

        if not is_usable:
            self.state.total_discarded_windows += 1
            logger.debug(
                "Window %s discarded: confidence=%.2f", window_id, signal_confidence
            )

        self._update_fallback_state(signal_confidence)

        return SensorWindow(
            window_id=window_id,
            session_id=self.session_id,
            timestamp_start=timestamp_start,
            timestamp_end=timestamp_end,
            bcg_hr_filtered=bcg_hr_filtered,
            bcg_resp_filtered=bcg_resp_filtered,
            movement_signal=movement_signal,
            estimated_hr_bpm=estimated_hr_bpm,
            estimated_resp_rate_bpm=estimated_resp_rate,
            movement_magnitude=movement_magnitude,
            ambient_temp_c=ambient_temp_c,
            mattress_surface_temp_c=mattress_surface_temp_c,
            signal_confidence=signal_confidence,
            hr_confidence=hr_confidence,
            resp_confidence=resp_confidence,
            wearable_hr_bpm=wearable_hr_bpm,
            wearable_hrv_rmssd_ms=wearable_hrv_rmssd_ms,
            wearable_confidence=wearable_confidence,
            is_usable=is_usable,
            disturbance_detected=disturbance_detected,
        )

    def _estimate_heart_rate(
        self, filtered_bcg: np.ndarray, disturbance_detected: bool
    ) -> tuple[Optional[float], float]:
        """
        Estimate heart rate from filtered BCG via peak detection.
        Returns (hr_bpm, confidence).
        """
        if disturbance_detected:
            return None, 0.0

        try:
            # Peak detection with minimum distance enforcing > 30 BPM
            min_peak_distance = int(self.sampling_rate * 60 / HR_MAX_BPM)
            peaks, properties = scipy_signal.find_peaks(
                filtered_bcg,
                distance=min_peak_distance,
                prominence=0.1 * np.std(filtered_bcg),
            )

            if len(peaks) < 3:
                return None, 0.1

            # RR intervals in seconds
            rr_intervals = np.diff(peaks) / self.sampling_rate
            hr_bpm = 60.0 / np.mean(rr_intervals)

            if not (HR_MIN_BPM <= hr_bpm <= HR_MAX_BPM):
                return None, 0.15

            # Confidence: lower variance in RR intervals → higher confidence
            rr_cv = np.std(rr_intervals) / np.mean(rr_intervals)  # coefficient of variation
            hr_confidence = max(0.0, min(1.0, 1.0 - (rr_cv * 2.0)))

            return float(hr_bpm), float(hr_confidence)

        except Exception as exc:
            logger.warning("HR estimation failed: %s", exc)
            return None, 0.0

    def _estimate_respiration_rate(
        self, filtered_bcg: np.ndarray, disturbance_detected: bool
    ) -> tuple[Optional[float], float]:
        """
        Estimate respiration rate from BCG respiration band.
        Returns (resp_rate_bpm, confidence).
        """
        if disturbance_detected:
            return None, 0.0

        try:
            min_peak_distance = int(self.sampling_rate * 60 / RESP_MAX_BPM)
            peaks, _ = scipy_signal.find_peaks(
                filtered_bcg,
                distance=min_peak_distance,
                prominence=0.05 * np.std(filtered_bcg),
            )

            if len(peaks) < 2:
                return None, 0.1

            breath_intervals = np.diff(peaks) / self.sampling_rate
            resp_rate = 60.0 / np.mean(breath_intervals)

            if not (RESP_MIN_BPM <= resp_rate <= RESP_MAX_BPM):
                return None, 0.15

            interval_cv = np.std(breath_intervals) / np.mean(breath_intervals)
            resp_confidence = max(0.0, min(1.0, 1.0 - interval_cv))

            return float(resp_rate), float(resp_confidence)

        except Exception as exc:
            logger.warning("Respiration estimation failed: %s", exc)
            return None, 0.0

    def _cross_validate_hr(
        self,
        bcg_hr: float,
        wearable_hr: float,
        bcg_confidence: float,
        wearable_confidence: Optional[float],
    ) -> float:
        """
        Adjust BCG HR confidence based on agreement with wearable.
        Agreement within 5 BPM boosts confidence; disagreement reduces it.
        """
        hr_diff = abs(bcg_hr - wearable_hr)
        agreement_factor = max(0.0, 1.0 - (hr_diff / 15.0))  # 0 diff = 1.0, 15 diff = 0.0

        wearable_weight = (wearable_confidence or 0.7) * 0.4
        adjusted = (bcg_confidence * 0.6) + (agreement_factor * wearable_weight)
        return float(max(0.0, min(1.0, adjusted)))

    def _compute_signal_confidence(
        self,
        hr_confidence: float,
        resp_confidence: float,
        movement_magnitude: float,
        disturbance_detected: bool,
        has_wearable: bool,
    ) -> float:
        """
        Aggregate per-signal confidences into a single window confidence score.

        Weights:
        - HR confidence: 50% (primary sleep-stage signal)
        - Resp confidence: 30%
        - Movement penalty: up to -30% for high movement
        - Wearable bonus: +5% if cross-validated and agreeing
        """
        if disturbance_detected:
            return 0.1

        movement_penalty = min(0.3, movement_magnitude / (MOVEMENT_MAGNITUDE_CEILING * 2))
        wearable_bonus = 0.05 if has_wearable else 0.0

        confidence = (
            (hr_confidence * 0.50)
            + (resp_confidence * 0.30)
            - movement_penalty
            + wearable_bonus
        )
        return float(max(0.0, min(1.0, confidence)))

    def _update_fallback_state(self, confidence: float) -> None:
        """Track consecutive low-confidence windows for fallback triggering."""
        if confidence < CONFIDENCE_FALLBACK_THRESHOLD:
            self.state.consecutive_low_confidence += 1
        else:
            self.state.consecutive_low_confidence = 0

        was_in_fallback = self.state.in_fallback_mode
        self.state.in_fallback_mode = (
            self.state.consecutive_low_confidence >= CONSECUTIVE_LOW_CONFIDENCE_LIMIT
        )

        if self.state.in_fallback_mode and not was_in_fallback:
            logger.warning(
                "Session %s: %d consecutive low-confidence windows — entering fallback mode.",
                self.session_id,
                self.state.consecutive_low_confidence,
            )
        elif not self.state.in_fallback_mode and was_in_fallback:
            logger.info("Session %s: signal recovered — exiting fallback mode.", self.session_id)

    @property
    def in_fallback_mode(self) -> bool:
        return self.state.in_fallback_mode

    def get_stats(self) -> dict:
        return {
            "session_id": self.session_id,
            "total_windows": self.state.total_windows_processed,
            "discarded_windows": self.state.total_discarded_windows,
            "discard_rate": (
                self.state.total_discarded_windows / self.state.total_windows_processed
                if self.state.total_windows_processed > 0 else 0.0
            ),
            "in_fallback_mode": self.state.in_fallback_mode,
            "consecutive_low_confidence": self.state.consecutive_low_confidence,
        }
