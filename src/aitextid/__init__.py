"""AI TEXT IDENTIFIER: explainable, scalable heuristics for spotting AI-written text."""

__version__ = "0.1.0"

from .scorer import Analysis, analyze  # noqa: E402,F401

__all__ = ["analyze", "Analysis", "__version__"]
