"""
discomfort_predictor.py

Predicts the probability of an imminent thermal discomfort micro-awakening.

This model works differently from the sleep stage classifier:
  - Sleep staging asks: "What stage are you in RIGHT NOW?"
  - Discomfort prediction asks: "Are you about to wake up because of temperature?"

That distinction matters. Someone in light sleep at 22°C may not be uncomfortable.
Someone in deep sleep with a rising surface temperature and increasing HR might be
about to experience a micro-awakening in the next 5–10 minutes.

Key signals the model learned to weight heavily:
  - HR creeping upward during expected-deep-sleep window (body fighting discomfort)
  - HRV suppression (stress response before awakening)
  - Surface temperature drifting upward while ambient stays constant
  - Increasing micro-movement frequency after a period of stillness
  - These signals 2–3 windows BEFORE the awakening were the strongest predictors

The model output is a probability [0.0, 1.0] — not a binary decision.
The safety controller uses this probability, weighted by sleep stage, to decide
whether and how much to adjust temperature proactively.

Threshold tuning:
  - We chose a low threshold (0.35) for triggering adjustment during deep sleep
    because false positives (unnecessary temp adjustment) are low-cost —
    a 0.3°C change during deep sleep is unnoticeable
  - High threshold (0.65) for light sleep/REM because users in lighter stages
    are more sensitive to changes and may wake up due to the adjustment itself
"""

import numpy as np
import logging
from dataclasses import dataclass
from typing import Optional, Deque
from collections import deque

logger = logging.getLogger(__name__)

try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


# Discomfort threshold by sleep stage
# Lower = more proactive adjustment; Higher = wait for stronger signal
DISCOMFORT_THRESHOLDS = {
    "DEEP_SLEEP": 0.35,     # Act early — user can't adjust consciously
    "LIGHT_SLEEP": 0.60,    # More cautious — adjustment might cause awakening
    "REM": 0.55,            # REM is fragile; conservative
    "AWAKE": 1.0,           # User is awake; they control their own temperature
    "UNKNOWN": 0.70,        # Unknown stage; conservative
}


@dataclass
class DiscomfortPrediction:
    discomfort_probability: float     # 0.0–1.0
    threshold_for_action: float       # Stage-specific threshold
    action_recommended: bool          # True if probability exceeds threshold
    dominant_signal: str              # Which feature contributed most (for explainability)
    model_mode: str                   # "GRU" or "HEURISTIC_FALLBACK"


if TORCH_AVAILABLE:
    class DiscomfortGRU(nn.Module):
        """
        GRU-based binary regressor predicting thermal discomfort probability.

        Simpler architecture than sleep classifier because the output space is
        simpler (scalar probability vs 4-class distribution).
        Uses GRU instead of LSTM — slightly fewer parameters, similar performance
        on this task in our ablation experiments.
        """
        INPUT_SIZE = 22
        HIDDEN_SIZE = 32
        NUM_LAYERS = 1

        def __init__(self):
            super().__init__()
            self.gru = nn.GRU(
                input_size=self.INPUT_SIZE,
                hidden_size=self.HIDDEN_SIZE,
                num_layers=self.NUM_LAYERS,
                batch_first=True,
            )
            self.head = nn.Sequential(
                nn.Linear(self.HIDDEN_SIZE, 16),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(16, 1),
                nn.Sigmoid(),
            )

        def forward(self, x):
            _, hidden = self.gru(x)
            last_hidden = hidden[-1]
            return self.head(last_hidden).squeeze(-1)


class DiscomfortPredictor:
    """
    Predicts thermal discomfort probability using GRU model with heuristic fallback.
    """

    SEQUENCE_LENGTH = 5  # Shorter lookback than sleep classifier

    def __init__(self, model_path: Optional[str] = None):
        self._buffer: Deque[np.ndarray] = deque(maxlen=self.SEQUENCE_LENGTH)
        self._model = None
        self._use_gru = False

        if TORCH_AVAILABLE and model_path:
            self._load_model(model_path)

    def _load_model(self, model_path: str) -> None:
        try:
            import torch
            self._model = DiscomfortGRU()
            self._model.load_state_dict(torch.load(model_path, map_location="cpu"))
            self._model.eval()
            self._use_gru = True
            logger.info("DiscomfortGRU loaded from %s", model_path)
        except Exception as exc:
            logger.warning("Failed to load GRU model: %s — using heuristic fallback.", exc)

    def predict(
        self,
        feature_vector: np.ndarray,
        sleep_stage: str,
        signal_confidence: float,
    ) -> DiscomfortPrediction:
        self._buffer.append(feature_vector)
        threshold = DISCOMFORT_THRESHOLDS.get(sleep_stage, 0.65)

        if self._use_gru and len(self._buffer) >= 2 and signal_confidence >= 0.50:
            prob, mode = self._gru_predict()
        else:
            prob, mode = self._heuristic_predict(feature_vector, sleep_stage)

        dominant_signal = self._identify_dominant_signal(feature_vector)

        return DiscomfortPrediction(
            discomfort_probability=prob,
            threshold_for_action=threshold,
            action_recommended=prob >= threshold,
            dominant_signal=dominant_signal,
            model_mode=mode,
        )

    def _gru_predict(self) -> tuple[float, str]:
        import torch
        seq = torch.FloatTensor(np.array(list(self._buffer))).unsqueeze(0)
        with torch.no_grad():
            prob = float(self._model(seq).item())
        return prob, "GRU"

    def _heuristic_predict(self, fv: np.ndarray, sleep_stage: str) -> tuple[float, str]:
        """
        Heuristic discomfort estimation.
        Feature indices match FeatureEngineer.to_model_input().
        """
        hr_trend = fv[5]               # Positive = HR rising (possible discomfort)
        movement = fv[13]              # Higher = more restless
        surface_temp_trend = fv[19]    # Positive = surface warming
        surface_ambient_delta = fv[18] # Positive = surface hotter than room

        score = 0.0

        # HR rising during sleep is a discomfort signal
        if hr_trend > 0.5:
            score += 0.25
        elif hr_trend > 0.2:
            score += 0.10

        # Movement increasing after stillness
        if movement > 0.8:
            score += 0.30
        elif movement > 0.4:
            score += 0.15

        # Surface temperature drifting warmer
        if surface_temp_trend is not None and surface_temp_trend > 0.1:
            score += 0.20

        # Surface already hot relative to room
        if surface_ambient_delta > 3.0:
            score += 0.20
        elif surface_ambient_delta > 1.5:
            score += 0.10

        return float(min(1.0, score)), "HEURISTIC_FALLBACK"

    def _identify_dominant_signal(self, fv: np.ndarray) -> str:
        """
        Return a human-readable label for the strongest discomfort signal.
        Used in audit trail and explainability outputs.
        """
        hr_trend = abs(fv[5])
        movement = fv[13]
        surface_trend = abs(fv[19]) if fv[19] != 0 else 0
        surface_delta = fv[18]

        signals = {
            "rising_heart_rate": hr_trend,
            "increased_movement": movement,
            "surface_temp_drift": surface_trend,
            "surface_overheating": max(0, surface_delta - 1.0),
        }
        return max(signals, key=signals.get)
