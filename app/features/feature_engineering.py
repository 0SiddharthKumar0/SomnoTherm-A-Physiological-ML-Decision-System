from dataclasses import dataclass


@dataclass
class EngineeredFeatures:

    hr_delta: float
    hrv_delta: float
    movement_delta: float
    surface_temp_delta: float


class FeatureEngineer:

    def extract(
        self,
        previous_reading,
        current_reading
    ):

        return EngineeredFeatures(

            hr_delta=round(
                current_reading.heart_rate -
                previous_reading.heart_rate,
                2
            ),

            hrv_delta=round(
                current_reading.hrv -
                previous_reading.hrv,
                2
            ),

            movement_delta=round(
                current_reading.movement -
                previous_reading.movement,
                2
            ),

            surface_temp_delta=round(
                current_reading.surface_temp -
                previous_reading.surface_temp,
                2
            )
        )