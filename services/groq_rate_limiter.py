from __future__ import annotations

class GroqAdmissionError(RuntimeError):
    def __init__(self, category: str, retry_after_seconds: int):
        self.category = category
        self.retry_after_seconds = retry_after_seconds
        super().__init__(category)


class GroqLimiterUnavailableError(RuntimeError):
    pass


class GroqProviderRateLimitError(RuntimeError):
    def __init__(self, retry_after_seconds: int):
        self.retry_after_seconds = retry_after_seconds
        super().__init__("provider_rate_limit")
