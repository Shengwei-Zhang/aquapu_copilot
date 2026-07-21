"""Application-specific exception hierarchy."""


class AquaPUError(Exception):
    """Base class for expected AquaPU Copilot failures."""


class ProviderConfigurationError(AquaPUError):
    """Raised when a selected external provider is not configured."""


class ProviderNotImplementedError(AquaPUError):
    """Raised for provider operations deferred beyond Milestone 1."""


class ProviderRequestError(AquaPUError):
    """Raised when an external model request fails safely."""


class ImportFileError(AquaPUError):
    """Raised when an uploaded experiment file cannot be parsed safely."""
