"""AI Phishing & Spam Detector — offline, from scratch, fictional data only."""

from .corpus import Email, generate_corpus
from .detector import Detector, Verdict

__all__ = ["Detector", "Email", "Verdict", "generate_corpus"]
__version__ = "1.0.0"
