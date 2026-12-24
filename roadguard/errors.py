"""Errors that are shown to the user as a plain message, without a traceback."""


class RoadGuardError(Exception):
    """Base class for problems the user can fix."""


class SourceError(RoadGuardError):
    """The webcam or video file cannot be opened."""


class ConfigError(RoadGuardError):
    """The lane configuration is missing or invalid."""


class WeightsError(RoadGuardError):
    """The model weights cannot be found or loaded."""


class OutputError(RoadGuardError):
    """The annotated video cannot be written."""
