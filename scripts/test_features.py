import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from app.simulation.sensor_simulator import SleepSessionSimulator
from app.features.feature_engineering import FeatureEngineer


def main():

    simulator = SleepSessionSimulator()

    engineer = FeatureEngineer()

    readings = list(simulator.stream_session())

    print(
        f"{'Time':<10}"
        f"{'HR Δ':<10}"
        f"{'HRV Δ':<10}"
        f"{'Move Δ':<10}"
        f"{'Temp Δ':<10}"
    )

    print("-" * 55)

    for i in range(1, 20):

        features = engineer.extract(
            readings[i - 1],
            readings[i]
        )

        print(
            f"{readings[i].timestamp_min:<10}"
            f"{features.hr_delta:<10}"
            f"{features.hrv_delta:<10}"
            f"{features.movement_delta:<10}"
            f"{features.surface_temp_delta:<10}"
        )


if __name__ == "__main__":
    main()