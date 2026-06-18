from dataclasses import dataclass
import random


@dataclass
class SensorReading:
    timestamp_min: float
    heart_rate: float
    hrv: float
    respiration_rate: float
    movement: float
    ambient_temp: float
    surface_temp: float
    sleep_stage: str


class SleepSessionSimulator:

    def __init__(self):
        self.session_duration = 480  # 8 hours
        self.window_minutes = 0.5    # 30 seconds

    def _get_stage(self, minute):

        if minute < 15:
            return "AWAKE"

        elif minute < 45:
            return "LIGHT_SLEEP"

        elif minute < 120:
            return "DEEP_SLEEP"

        elif minute < 150:
            return "REM"

        elif minute < 240:
            return "DEEP_SLEEP"

        elif minute < 270:
            return "REM"

        elif minute < 420:
            return "LIGHT_SLEEP"

        return "AWAKE"

    def _generate_stage_values(self, stage):

        if stage == "AWAKE":
            return {
                "heart_rate": random.uniform(70, 80),
                "hrv": random.uniform(25, 40),
                "respiration_rate": random.uniform(14, 18),
                "movement": random.uniform(0.8, 1.5)
            }

        if stage == "LIGHT_SLEEP":
            return {
                "heart_rate": random.uniform(60, 70),
                "hrv": random.uniform(35, 55),
                "respiration_rate": random.uniform(12, 16),
                "movement": random.uniform(0.4, 0.8)
            }

        if stage == "DEEP_SLEEP":
            return {
                "heart_rate": random.uniform(50, 60),
                "hrv": random.uniform(50, 80),
                "respiration_rate": random.uniform(10, 14),
                "movement": random.uniform(0.1, 0.3)
            }

        return {
            "heart_rate": random.uniform(60, 75),
            "hrv": random.uniform(35, 60),
            "respiration_rate": random.uniform(12, 18),
            "movement": random.uniform(0.2, 0.6)
        }

    def stream_session(self):

        current_minute = 0.0

        while current_minute < self.session_duration:

            stage = self._get_stage(current_minute)

            values = self._generate_stage_values(stage)

            ambient_temp = 20.0

            surface_temp = 19.5

            # Thermal drift event
            if 180 <= current_minute <= 240:

                progress = (current_minute - 180) / 60

                surface_temp += progress * 2.5

            # Disturbance event
            if 120 <= current_minute <= 122:

                values["movement"] += 1.5
                values["heart_rate"] += 15

            yield SensorReading(
                timestamp_min=current_minute,
                heart_rate=round(values["heart_rate"], 2),
                hrv=round(values["hrv"], 2),
                respiration_rate=round(values["respiration_rate"], 2),
                movement=round(values["movement"], 2),
                ambient_temp=round(ambient_temp, 2),
                surface_temp=round(surface_temp, 2),
                sleep_stage=stage
            )

            current_minute += self.window_minutes