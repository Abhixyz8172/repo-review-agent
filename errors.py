class ToolError(Exception):
    """A recoverable tool failure. The message is shown to the LLM so it can adapt."""


class TransientToolError(ToolError):
    """A failure worth retrying automatically (timeouts, 5xx, connection resets)."""


class LLMUnavailable(Exception):
    """The LLM provider could not be reached after retries."""


class ConfigError(Exception):
    """Missing or invalid configuration."""
