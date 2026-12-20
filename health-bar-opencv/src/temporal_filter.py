
class TemporalFilter:

    STATE_ORDER = {
        "empty": 0,
        "low": 1,
        "medium": 2,
        "full": 3
    }

    def __init__(self, config):

        self.min_confidence = config.get(
            "min_confidence", 0.60
        )

        self.initial_ms = config.get(
            "initial_confirmation_ms", 70
        )

        self.damage_ms = config.get(
            "damage_confirmation_ms", 70
        )

        self.recovery_ms = config.get(
            "recovery_confirmation_ms", 400
        )

        self.empty_ms = config.get(
            "empty_confirmation_ms", 140
        )

        self.max_uncertain_ms = config.get(
            "max_uncertain_ms", 350
        )

        self.max_gap_ms = config.get(
            "max_observation_gap_ms", 200
        )

        self.reset()

    def reset(self):

        self.state = "unknown"

        self.candidate = None
        self.candidate_since = None

        self.uncertain_since = None
        self.last_timestamp = None

    def clear_candidate(self):

        self.candidate = None
        self.candidate_since = None

    def required_confirmation(self, label):

        if label == "empty":
            return self.empty_ms

        if self.state == "unknown":
            return self.initial_ms

        current = self.STATE_ORDER[self.state]
        proposed = self.STATE_ORDER[label]

        if proposed < current:
            return self.damage_ms

        if proposed > current:
            return self.recovery_ms

        return 0

    def update(self, label, confidence, timestamp):

        # O timestamp recebido está em segundos.
        # Os parâmetros estão em milissegundos.

        now = timestamp * 1000

        if self.last_timestamp is not None:

            gap = now - self.last_timestamp

            if gap > self.max_gap_ms or gap < 0:
                self.reset()

        self.last_timestamp = now

        # Predição inválida ou de baixa confiança.

        if (
            label not in self.STATE_ORDER
            or not confidence >= self.min_confidence
        ):

            self.clear_candidate()

            if self.uncertain_since is None:
                self.uncertain_since = now

            elapsed = now - self.uncertain_since

            if elapsed >= self.max_uncertain_ms:
                self.state = "unknown"

            return self.state

        self.uncertain_since = None

        # O modelo confirmou o estado atual.

        if label == self.state:

            self.clear_candidate()

            return self.state

        # Iniciar uma nova transição candidata.

        if label != self.candidate:

            self.candidate = label
            self.candidate_since = now

        elapsed = now - self.candidate_since

        required = self.required_confirmation(
            label
        )

        # Confirmar a transição somente depois
        # do intervalo mínimo necessário.

        if elapsed >= required:

            self.state = label

            self.clear_candidate()

        return self.state
