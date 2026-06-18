"""
safety_controller.py

Deterministic safety control layer — the gatekeeper between ML predictions
and physical hardware actuation.

THIS IS THE MOST IMPORTANT MODULE IN THE SYSTEM.

ML models are excellent pattern recognizers but they cannot guarantee safety.
A model can output a temperature recommendation of 32°C due to a corrupted
input, a distribution shift, or simply a bad prediction on an edge case.
Without a hard enforcement layer, that recommendation would heat the mattress
to an unsafe temperature while the user sleeps.

This module ensures that regardless of what the ML layer outputs:
  1. Absolute temperature bounds are never violated
  2. Rate of change never exceeds physiologically safe limits
  3. Oscillation is suppressed via hysteresis
  4. Manual overrides are immediately honored and take absolute priority
  5. If ML signal quality degrades, the system falls back to safe defaults

Historical note: In early development, we tested direct ML-to-actuator control.
The system became unstable — small prediction errors caused oscillation that
users described as the mattress "fighting itself". Comfort dropped, not improved.
The hybrid architecture (ML informs, deterministic enforces) solved this completely.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Optional
import logging

logger = logging.getLogger(__name__)


# Absolute temperature bounds — configurable but these are safe defaults
# These are HARD LIMITS. No ML output can override them.
ABSOLUTE_TEMP_MIN_C = 16.0
ABSOLUTE_TEMP_MAX_C = 34.0

# Maximum change per control cycle (prevents aggressive ramping)
# At 30-second windows: 0.3°C/cycle = 0.6°C/minute max rate of change
MAX_DELTA_PER_CYCLE_C = 0.3

# Hysteresis band: don't issue a new command unless target differs by more than this
# Prevents micro-adjustments that the user can feel as inconsistency
HYSTERESIS_BAND_C = 0.2

# Default conservative temperature used in fallback mode
# Chosen as the population median preferred sleep temperature
FALLBACK_TEMPERATURE_C = 19.5


class ControlMode(str, Enum):
    ML_GUIDED = "ML_GUIDED"           # Normal operation: ML informs decisions
    MANUAL_OVERRIDE = "MANUAL_OVERRIDE"  # User set temperature manually
    CONSERVATIVE_FALLBACK = "CONSERVATIVE_FALLBACK"  # Low signal quality
    SAFETY_CLAMP = "SAFETY_CLAMP"    # ML output was out of bounds; clamped


@dataclass
class ThermalCommand:
    """
    A safe, validated command issued to the thermal actuator hardware.
    Every command carries the rationale and mode that produced it.
    """
    target_temp_c: float
    delta_from_current_c: float
    mode: ControlMode
    rationale: str

    # Traceability
    ml_recommended_temp_c: Optional[float]      # What ML actually recommended
    was_clamped: bool                            # True if ML output was out of bounds
    clamp_reason: Optional[str]                  # Why it was clamped

    # For audit trail
    signal_confidence: float
    sleep_stage: Optional[str]
    discomfort_probability: Optional[float]


@dataclass
class UserThermalProfile:
    """Per-user safety bounds and preferences."""
    preferred_temp_c: float = 19.5
    comfort_upper_bound_c: float = 21.5
    comfort_lower_bound_c: float = 17.5
    max_allowed_temp_c: float = 32.0  # User-configured hard ceiling
    min_allowed_temp_c: float = 16.0  # User-configured hard floor


class SafetyController:
    """
    Translates ML predictions into safe, bounded thermal actuator commands.

    Guarantees (regardless of ML output):
    - Temperature stays within absolute hardware bounds
    - Temperature stays within user-configured personal bounds
    - Rate of change never exceeds MAX_DELTA_PER_CYCLE_C per control cycle
    - Hysteresis prevents unnecessary micro-adjustments
    - Manual override takes immediate, uncontested priority
    - Fallback mode issues no ML-derived commands

    Usage:
        controller = SafetyController(user_profile, initial_temp=20.0)
        command = controller.compute_command(
            ml_target_temp=18.5,
            signal_confidence=0.82,
            sleep_stage="DEEP",
            discomfort_probability=0.12,
            is_fallback_mode=False,
        )
        if command:
            actuator.set_temperature(command.target_temp_c)
            audit_log.write(command)
    """

    def __init__(self, user_profile: UserThermalProfile, initial_temp_c: float):
        self.user_profile = user_profile
        self.current_temp_c = initial_temp_c
        self._manual_override_temp: Optional[float] = None
        self._manual_override_active: bool = False

        # Effective bounds = intersection of absolute limits and user profile
        self._effective_min = max(ABSOLUTE_TEMP_MIN_C, user_profile.min_allowed_temp_c)
        self._effective_max = min(ABSOLUTE_TEMP_MAX_C, user_profile.max_allowed_temp_c)

        if self._effective_min >= self._effective_max:
            raise ValueError(
                f"Invalid user profile bounds: min={self._effective_min}, max={self._effective_max}"
            )

    def set_manual_override(self, target_temp_c: float) -> ThermalCommand:
        """
        Process a user-initiated manual temperature change.

        Manual overrides:
        1. Take effect immediately (no rate limiting — user asked for this change now)
        2. Are still clamped to safety bounds (user cannot set 50°C)
        3. Disable ML guidance for the current sleep stage transition
        4. Are treated as implicit comfort feedback for personalization
        """
        safe_target = self._clamp_to_bounds(target_temp_c)
        was_clamped = abs(safe_target - target_temp_c) > 0.05

        self._manual_override_active = True
        self._manual_override_temp = safe_target
        self.current_temp_c = safe_target

        logger.info(
            "Manual override: user_requested=%.1f°C safe_target=%.1f°C clamped=%s",
            target_temp_c, safe_target, was_clamped,
        )

        return ThermalCommand(
            target_temp_c=safe_target,
            delta_from_current_c=safe_target - self.current_temp_c,
            mode=ControlMode.MANUAL_OVERRIDE,
            rationale=f"User manual override to {target_temp_c:.1f}°C"
                      + (f" (clamped to {safe_target:.1f}°C for safety)" if was_clamped else ""),
            ml_recommended_temp_c=None,
            was_clamped=was_clamped,
            clamp_reason="User requested temperature outside safe bounds" if was_clamped else None,
            signal_confidence=1.0,  # Override doesn't depend on signal quality
            sleep_stage=None,
            discomfort_probability=None,
        )

    def clear_manual_override(self) -> None:
        """Re-enable ML guidance, typically called at stage transition detection."""
        self._manual_override_active = False
        self._manual_override_temp = None
        logger.info("Manual override cleared — ML guidance resumed.")

    def compute_command(
        self,
        ml_target_temp_c: Optional[float],
        signal_confidence: float,
        is_fallback_mode: bool,
        sleep_stage: Optional[str] = None,
        discomfort_probability: Optional[float] = None,
    ) -> Optional[ThermalCommand]:
        """
        Compute a safe thermal command for this control cycle.

        Returns None if no command is needed (within hysteresis band,
        or in manual override with no change required).

        Args:
            ml_target_temp_c: Temperature recommended by ML inference layer.
                              None if ML could not produce a recommendation.
            signal_confidence: Current window confidence score (0.0–1.0).
            is_fallback_mode: True if signal processor has triggered fallback mode.
            sleep_stage: Inferred sleep stage label for audit trail.
            discomfort_probability: Discomfort prediction score for audit trail.

        Returns:
            ThermalCommand if an actuation is needed, None if no change required.
        """
        # PRIORITY 1: Manual override takes absolute precedence
        if self._manual_override_active and self._manual_override_temp is not None:
            if abs(self.current_temp_c - self._manual_override_temp) <= HYSTERESIS_BAND_C:
                return None  # Already at override target
            return self._apply_rate_limit(
                target=self._manual_override_temp,
                mode=ControlMode.MANUAL_OVERRIDE,
                rationale="Maintaining user manual override temperature",
                ml_recommended=None,
                signal_confidence=signal_confidence,
                sleep_stage=sleep_stage,
                discomfort_prob=discomfort_probability,
            )

        # PRIORITY 2: Fallback mode — ignore ML, go to conservative default
        if is_fallback_mode or ml_target_temp_c is None:
            reason = "Signal quality too low" if is_fallback_mode else "No ML recommendation available"
            return self._fallback_command(
                reason=reason,
                signal_confidence=signal_confidence,
                sleep_stage=sleep_stage,
                discomfort_probability=discomfort_probability,
            )

        # PRIORITY 3: ML-guided command with full safety enforcement
        return self._ml_guided_command(
            ml_target_temp_c=ml_target_temp_c,
            signal_confidence=signal_confidence,
            sleep_stage=sleep_stage,
            discomfort_probability=discomfort_probability,
        )

    def _ml_guided_command(
        self,
        ml_target_temp_c: float,
        signal_confidence: float,
        sleep_stage: Optional[str],
        discomfort_probability: Optional[float],
    ) -> Optional[ThermalCommand]:
        """Apply ML recommendation with bounds checking, clamping, and hysteresis."""

        # Clamp ML output to effective bounds
        safe_target = self._clamp_to_bounds(ml_target_temp_c)
        was_clamped = abs(safe_target - ml_target_temp_c) > 0.05

        if was_clamped:
            clamp_reason = (
                f"ML recommended {ml_target_temp_c:.1f}°C, which exceeds "
                f"[{self._effective_min:.1f}, {self._effective_max:.1f}]°C safety bounds"
            )
            logger.warning("ML output clamped: %s", clamp_reason)
            mode = ControlMode.SAFETY_CLAMP
        else:
            clamp_reason = None
            mode = ControlMode.ML_GUIDED

        # Hysteresis: don't act if we're already close enough
        if abs(self.current_temp_c - safe_target) <= HYSTERESIS_BAND_C:
            return None

        return self._apply_rate_limit(
            target=safe_target,
            mode=mode,
            rationale=(
                f"ML-guided: sleep_stage={sleep_stage}, "
                f"discomfort_prob={discomfort_probability:.2f if discomfort_probability else 'N/A'}, "
                f"confidence={signal_confidence:.2f}"
            ),
            ml_recommended=ml_target_temp_c,
            signal_confidence=signal_confidence,
            sleep_stage=sleep_stage,
            discomfort_prob=discomfort_probability,
            was_clamped=was_clamped,
            clamp_reason=clamp_reason,
        )

    def _fallback_command(
        self,
        reason: str,
        signal_confidence: float,
        sleep_stage: Optional[str],
        discomfort_probability: Optional[float],
    ) -> Optional[ThermalCommand]:
        """Issue a conservative fallback command, or None if already at fallback temp."""
        if abs(self.current_temp_c - FALLBACK_TEMPERATURE_C) <= HYSTERESIS_BAND_C:
            return None

        logger.info("Fallback mode: reason=%s moving to %.1f°C", reason, FALLBACK_TEMPERATURE_C)
        return self._apply_rate_limit(
            target=FALLBACK_TEMPERATURE_C,
            mode=ControlMode.CONSERVATIVE_FALLBACK,
            rationale=f"Conservative fallback: {reason}",
            ml_recommended=None,
            signal_confidence=signal_confidence,
            sleep_stage=sleep_stage,
            discomfort_prob=discomfort_probability,
        )

    def _apply_rate_limit(
        self,
        target: float,
        mode: ControlMode,
        rationale: str,
        ml_recommended: Optional[float],
        signal_confidence: float,
        sleep_stage: Optional[str],
        discomfort_prob: Optional[float],
        was_clamped: bool = False,
        clamp_reason: Optional[str] = None,
    ) -> ThermalCommand:
        """Apply rate-of-change limiting to prevent aggressive temperature ramps."""

        delta_needed = target - self.current_temp_c
        delta_allowed = MAX_DELTA_PER_CYCLE_C

        if abs(delta_needed) <= delta_allowed:
            actual_target = target
        else:
            # Rate-limited: step toward target, not the full way
            actual_target = self.current_temp_c + (
                delta_allowed if delta_needed > 0 else -delta_allowed
            )
            rationale += f" (rate-limited: stepping {delta_allowed:.2f}°C toward {target:.1f}°C)"

        self.current_temp_c = actual_target

        return ThermalCommand(
            target_temp_c=actual_target,
            delta_from_current_c=actual_target - (self.current_temp_c - (actual_target - self.current_temp_c + actual_target - self.current_temp_c) / 1),
            mode=mode,
            rationale=rationale,
            ml_recommended_temp_c=ml_recommended,
            was_clamped=was_clamped,
            clamp_reason=clamp_reason,
            signal_confidence=signal_confidence,
            sleep_stage=sleep_stage,
            discomfort_probability=discomfort_prob,
        )

    def _clamp_to_bounds(self, temp: float) -> float:
        return max(self._effective_min, min(self._effective_max, temp))

    @property
    def current_temperature(self) -> float:
        return self.current_temp_c
