import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from app.simulation.sensor_simulator import SleepSessionSimulator
from app.models.sleep_stage_model import SleepStageModel


def main():

    simulator = SleepSessionSimulator()
    model = SleepStageModel()

    print(
        f"{'Time':<8}"
        f"{'True Stage':<15}"
        f"{'Predicted':<15}"
        f"{'HR':<8}"
        f"{'HRV':<8}"
        f"{'Move':<8}"
    )

    print("-" * 70)

    for index, reading in enumerate(simulator.stream_session()):

        predicted_stage = model.predict(reading)

        print(
            f"{reading.timestamp_min:<8}"
            f"{reading.sleep_stage:<15}"
            f"{predicted_stage:<15}"
            f"{reading.heart_rate:<8}"
            f"{reading.hrv:<8}"
            f"{reading.movement:<8}"
        )

        if index >= 30:
            break


if __name__ == "__main__":
    main()