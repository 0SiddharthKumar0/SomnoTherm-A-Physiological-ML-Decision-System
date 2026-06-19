import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from app.simulation.sensor_simulator import SleepSessionSimulator
from app.models.discomfort_predictor import DiscomfortPredictor
from app.control.safety_controller import SafetyController


def main():

    simulator = SleepSessionSimulator()

    predictor = DiscomfortPredictor()

    controller = SafetyController()

    print(
        f"{'Time':<10}"
        f"{'Discomfort':<15}"
        f"{'Action':<15}"
        f"{'Current Temp':<15}"
        f"{'Desired Temp':<15}"
    )

    print("-" * 60)

    for reading in simulator.stream_session():

        if 170 <= reading.timestamp_min <= 250:

            discomfort = predictor.predict(reading)

            decision = controller.update(discomfort)

            print(
                f"{reading.timestamp_min:<10}"
                f"{discomfort:<15.2f}"
                f"{decision['action']:<15}"
                f"{decision['target_temperature']:<15}"
                f"{decision['desired_temperature']:<15}"
            )


if __name__ == "__main__":
    main()