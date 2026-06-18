"""
sleep_stage_classifier.py

LSTM-based sleep stage inference from physiological feature vectors.

Infers one of four sleep stages per 30-second window:
  AWAKE | LIGHT_SLEEP | DEEP_SLEEP | REM

IMPORTANT — CLINICAL DISCLAIMER:
These are algorithmic inferences, not medical sleep stage diagnoses.
They were validated against wearable-derived PSG-approximate labels,
not polysomnography. The system focuses on consistency and actionability
(predicting thermal responses) rather than clinical accuracy.

Architecture choice: LSTM/GRU over Transformer
  - Sleep staging is a sequential classification problem
  - Each window's stage is heavily dependent on the trajectory of prior windows
  - AWAKE → LIGHT → DEEP is a typical arc; AWAKE → DEEP directly is physiologically unusual
  - LSTM captures this sequential dependency naturally
  - Transformers work but are overparameterized for the feature count and window lengths here

Output: probabilistic stage distribution + confidence score
  - Confidence is derived from the entropy of the output distribution
  - High entropy (flat distribution) = uncertain → low confidence → may trigger fallback
"""

import numpy as np
import logging
from enum import Enum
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
    logger.warning("PyTorch not available. Running in rule-based fallback mode.")


class SleepStage(str, Enum):
    AWAKE = "AWAKE"
    LIGHT_SLEEP = "LIGHT_SLEEP"
    DEEP_SLEEP = "DEEP_SLEEP"
    REM = "REM"
    UNKNOWN = "UNKNOWN"


# Thermal target offsets from user's preferred baseline per stage
# These inform the ML-guided temperature targets in the inference service
STAGE_THERMAL_OFFSETS_C = {
    SleepStage.AWAKE: 0.0,         # No adjustment from preferred baseline
    SleepStage.LIGHT_SLEEP: -0.5,  # Slight cooling as sleep begins
    SleepStage.DEEP_SLEEP: -1.5,   # Deepest cooling — core temp drop is natural
    SleepStage.REM: -0.3,          # REM: thermoregulation is reduced, conservative
    SleepStage.UNKNOWN: 0.0,       # No adjustment when stage is unknown
}


@dataclass
class StageInferenceResult:
    """Output of one sleep stage inference call."""
    predicted_stage: SleepStage
    stage_probabilities: dict           # {SleepStage: float}
    confidence: float                   # 0.0–1.0 (derived from output distribution entropy)
    thermal_offset_c: float             # Recommended temp offset for this stage
    model_mode: str                     # "LSTM" or "RULE_BASED_FALLBACK"
    sequence_length_used: int           # How many prior windows were used


# ---- PyTorch model definition ----

if TORCH_AVAILABLE:
    class SleepStageLSTM(nn.Module):
        """
        LSTM-based sleep stage classifier.

        Input:  Sequence of feature vectors, shape (batch, seq_len, input_size)
        Output: Stage logits, shape (batch, num_classes=4)

        Architecture:
          - 2-layer bidirectional LSTM to capture both forward trajectory and
            recent context going backward
          - Dropout between layers for regularization
          - Final linear layer → softmax probabilities
        """

        INPUT_SIZE = 22          # Matches FeatureEngineer.to_model_input() output
        HIDDEN_SIZE = 64
        NUM_LAYERS = 2
        NUM_CLASSES = 4          # AWAKE, LIGHT, DEEP, REM
        DROPOUT = 0.3

        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(
                input_size=self.INPUT_SIZE,
                hidden_size=self.HIDDEN_SIZE,
                num_layers=self.NUM_LAYERS,
                batch_first=True,
                bidirectional=True,
                dropout=self.DROPOUT if self.NUM_LAYERS > 1 else 0.0,
            )
            # Bidirectional doubles hidden size
            self.fc = nn.Linear(self.HIDDEN_SIZE * 2, self.NUM_CLASSES)
            self.dropout = nn.Dropout(self.DROPOUT)

        def forward(self, x):
            # x: (batch, seq_len, input_size)
            lstm_out, _ = self.lstm(x)
            # Use the last timestep output for classification
            last_out = lstm_out[:, -1, :]
            dropped = self.dropout(last_out)
            logits = self.fc(dropped)
            return logits


STAGE_INDEX_MAP = {
    0: SleepStage.AWAKE,
    1: SleepStage.LIGHT_SLEEP,
    2: SleepStage.DEEP_SLEEP,
    3: SleepStage.REM,
}


class SleepStageClassifier:
    """
    Inference wrapper around the trained SleepStageLSTM model.

    Maintains a rolling sequence buffer because the LSTM requires a sequence
    of prior windows, not just the current window.

    Falls back to rule-based heuristics if:
    - PyTorch is unavailable
    - Model weights file is missing
    - Signal confidence is too low
    """

    SEQUENCE_LENGTH = 10    # Number of prior windows fed into LSTM
    MIN_SEQUENCE = 3        # Minimum windows before LSTM is used

    def __init__(self, model_path: Optional[str] = None):
        self._sequence_buffer: Deque[np.ndarray] = deque(maxlen=self.SEQUENCE_LENGTH)
        self._model = None
        self._use_lstm = False

        if TORCH_AVAILABLE and model_path:
            self._load_model(model_path)

    def _load_model(self, model_path: str) -> None:
        try:
            import torch
            self._model = SleepStageLSTM()
            state_dict = torch.load(model_path, map_location="cpu")
            self._model.load_state_dict(state_dict)
            self._model.eval()
            self._use_lstm = True
            logger.info("SleepStageLSTM loaded from %s", model_path)
        except Exception as exc:
            logger.warning("Failed to load LSTM model: %s — using rule-based fallback.", exc)
            self._use_lstm = False

    def infer(self, feature_vector: np.ndarray, signal_confidence: float) -> StageInferenceResult:
        """
        Infer sleep stage from the current feature vector.

        The feature vector is appended to the rolling sequence buffer.
        If buffer is long enough and confidence is sufficient, LSTM is used.
        Otherwise, rule-based heuristics provide a best-effort inference.
        """
        self._sequence_buffer.append(feature_vector)
        seq_len = len(self._sequence_buffer)

        if self._use_lstm and seq_len >= self.MIN_SEQUENCE and signal_confidence >= 0.55:
            return self._lstm_infer(seq_len, signal_confidence)
        else:
            return self._rule_based_infer(feature_vector, signal_confidence, seq_len)

    def _lstm_infer(self, seq_len: int, signal_confidence: float) -> StageInferenceResult:
        import torch
        sequence = np.array(list(self._sequence_buffer))  # (seq_len, 22)
        tensor = torch.FloatTensor(sequence).unsqueeze(0)  # (1, seq_len, 22)

        with torch.no_grad():
            logits = self._model(tensor)
            probs = torch.softmax(logits, dim=-1).squeeze(0).numpy()

        predicted_idx = int(np.argmax(probs))
        predicted_stage = STAGE_INDEX_MAP[predicted_idx]

        # Confidence from distribution entropy: low entropy = concentrated = high confidence
        entropy = -np.sum(probs * np.log(probs + 1e-9))
        max_entropy = np.log(4)  # log(num_classes)
        confidence = float(1.0 - (entropy / max_entropy))
        # Modulate by signal quality
        confidence = confidence * signal_confidence

        stage_probs = {STAGE_INDEX_MAP[i]: float(probs[i]) for i in range(4)}

        return StageInferenceResult(
            predicted_stage=predicted_stage,
            stage_probabilities=stage_probs,
            confidence=confidence,
            thermal_offset_c=STAGE_THERMAL_OFFSETS_C[predicted_stage],
            model_mode="LSTM",
            sequence_length_used=seq_len,
        )

    def _rule_based_infer(
        self,
        fv: np.ndarray,
        signal_confidence: float,
        seq_len: int,
    ) -> StageInferenceResult:
        """
        Heuristic fallback using physiological thresholds.
        Less accurate than LSTM but provides a safe best-effort result.

        Feature vector index mapping matches FeatureEngineer.to_model_input():
          0: hr_bpm, 5: hr_trend_slope, 13: movement_magnitude, 20: elapsed_minutes
        """
        hr = fv[0]
        hr_trend = fv[5]
        movement = fv[13]
        elapsed_min = fv[20]

        if signal_confidence < 0.3 or hr == 0.0:
            stage = SleepStage.UNKNOWN
        elif movement > 1.5:
            stage = SleepStage.AWAKE
        elif elapsed_min < 10:
            stage = SleepStage.LIGHT_SLEEP
        elif hr < 58 and hr_trend < -0.2 and movement < 0.3:
            stage = SleepStage.DEEP_SLEEP
        elif hr > 65 and movement < 0.5 and elapsed_min > 60:
            stage = SleepStage.REM
        elif hr < 65 and movement < 0.8:
            stage = SleepStage.LIGHT_SLEEP
        else:
            stage = SleepStage.LIGHT_SLEEP  # Conservative default

        probs = {s: 0.1 for s in SleepStage if s != SleepStage.UNKNOWN}
        probs[stage] = 0.6

        return StageInferenceResult(
            predicted_stage=stage,
            stage_probabilities=probs,
            confidence=signal_confidence * 0.6,  # Rule-based is less reliable
            thermal_offset_c=STAGE_THERMAL_OFFSETS_C.get(stage, 0.0),
            model_mode="RULE_BASED_FALLBACK",
            sequence_length_used=seq_len,
        )
