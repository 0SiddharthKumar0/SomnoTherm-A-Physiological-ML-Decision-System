class SleepStageModel:

    def predict(self, reading):

        hr = reading.heart_rate
        hrv = reading.hrv
        movement = reading.movement

        if movement > 1.0:
            return "AWAKE"

        if hr < 60 and hrv > 50 and movement < 0.4:
            return "DEEP_SLEEP"

        if 60 <= hr <= 75 and movement < 0.8:
            return "REM"

        return "LIGHT_SLEEP"