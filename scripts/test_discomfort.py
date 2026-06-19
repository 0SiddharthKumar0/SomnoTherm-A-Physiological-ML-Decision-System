import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from app.simulation.sensor_simulator import SleepSessionSimulator
from app.models.discomfort_predictor import DiscomfortPredictor


def main():

    simulator = SleepSessionSimulator()
    predictor = DiscomfortPredictor()

    print(
        f"{'Time':<10}"
        f"{'Surface Temp':<15}"
        f"{'HR':<10}"
        f"{'Movement':<10}"
        f"{'Discomfort':<12}"
    )

    print("-" * 60)

    for reading in simulator.stream_session():

        score = predictor.predict(reading)

        # Show only around the thermal drift period
        if 170 <= reading.timestamp_min <= 250:

            print(
                f"{reading.timestamp_min:<10}"
                f"{reading.surface_temp:<15}"
                f"{reading.heart_rate:<10}"
                f"{reading.movement:<10}"
                f"{score:<12.2f}"
            )


if __name__ == "__main__":
    main()