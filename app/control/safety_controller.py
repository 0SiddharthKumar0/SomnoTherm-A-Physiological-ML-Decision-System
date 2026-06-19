class SafetyController:

    def __init__(self):

        self.current_temperature = 19.5

        self.min_temp = 16.0
        self.max_temp = 24.0

        self.max_step = 0.1

    def _calculate_target_temperature(
        self,
        discomfort_score
    ):

        if discomfort_score >= 0.8:
            return 18.0

        if discomfort_score >= 0.6:
            return 18.5

        if discomfort_score >= 0.4:
            return 19.0

        return 19.5

    def update(self, discomfort_score):

        target_temp = self._calculate_target_temperature(
            discomfort_score
        )

        action = "HOLD"

        if self.current_temperature > target_temp:

            self.current_temperature -= self.max_step

            action = "COOL"

        elif self.current_temperature < target_temp:

            self.current_temperature += self.max_step

            action = "WARM"

        self.current_temperature = max(
            self.min_temp,
            min(
                self.current_temperature,
                self.max_temp
            )
        )

        return {
            "action": action,
            "target_temperature": round(
                self.current_temperature,
                2
            ),
            "desired_temperature": target_temp
        }