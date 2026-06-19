class DiscomfortPredictor:

    def predict(self, reading):

        score = 0.0

        # Surface temperature rising
        if reading.surface_temp > 20:
            score += 0.4

        # Elevated HR
        if reading.heart_rate > 70:
            score += 0.2

        # Increased movement
        if reading.movement > 0.8:
            score += 0.2

        # Warm mattress
        if reading.surface_temp > 21:
            score += 0.2

        return min(score, 1.0)