"""Context-aware backchannel filter for voice agents.

This module provides logic to distinguish between passive user acknowledgements
(e.g., "yeah", "ok", "hmm") and active interruptions (e.g., "wait", "stop").
Backchannel words are ignored when the agent is speaking, preventing unnecessary
interruptions while still allowing genuine user commands.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal

# Default backchannel words - ignored when agent is speaking
DEFAULT_BACKCHANNEL_WORDS: tuple[str, ...] = (
    "yeah",
    "yes",
    "ok",
    "okay",
    "hmm",
    "right",
    "uh-huh",
    "uh huh",
    "sure",
    "mhm",
    "aha",
    "yep",
    "yup",
    "mm",
    "mm-hmm",
    "got it",
    "i see",
)

# Default interruption words - always trigger interruption even with backchannels
DEFAULT_INTERRUPTION_WORDS: tuple[str, ...] = (
    "wait",
    "stop",
    "hold on",
    "no",
    "pause",
    "excuse me",
    "actually",
    "but",
    "however",
    "hang on",
    "one moment",
    "just a second",
    "wait a second",
    "wait a minute",
)


@dataclass
class BackchannelConfig:
    """Configuration for backchannel filtering.

    Attributes:
        backchannel_words: Words to ignore when agent is speaking.
            User speech containing only these words will not interrupt the agent.
        interruption_words: Words that always cause interruption.
            If any of these words appear in user speech, the agent will be interrupted
            even if backchannel words are also present.
    """

    backchannel_words: tuple[str, ...] = field(default_factory=lambda: DEFAULT_BACKCHANNEL_WORDS)
    interruption_words: tuple[str, ...] = field(default_factory=lambda: DEFAULT_INTERRUPTION_WORDS)


# Classification result type
BackchannelClassification = Literal["ignore", "interrupt", "respond"]


class BackchannelFilter:
    """Filter for distinguishing backchannels from interruptions.

    The filter analyzes transcribed user speech and classifies it based on:
    1. Whether the agent is currently speaking
    2. Whether the speech contains interruption keywords
    3. Whether the speech contains only backchannel words

    Logic matrix:
    - Agent speaking + backchannel only → IGNORE (agent continues)
    - Agent speaking + interruption word → INTERRUPT (agent stops)
    - Agent speaking + substantive content → INTERRUPT (agent stops)
    - Agent silent + any input → RESPOND (normal conversation)
    """

    def __init__(self, config: BackchannelConfig | None = None) -> None:
        self._config = config or BackchannelConfig()
        # Pre-compile patterns for efficient matching
        self._backchannel_pattern = self._build_pattern(self._config.backchannel_words)
        self._interruption_pattern = self._build_pattern(self._config.interruption_words)

    @property
    def config(self) -> BackchannelConfig:
        return self._config

    @staticmethod
    def _build_pattern(words: tuple[str, ...]) -> re.Pattern[str]:
        """Build a regex pattern for word matching.

        Creates a pattern that matches any of the words as complete words
        (not partial matches), case-insensitive.
        """
        if not words:
            # Pattern that never matches
            return re.compile(r"(?!)")
        # Escape special regex characters and join with alternation
        escaped = [re.escape(word) for word in words]
        # Match as whole words using word boundaries
        pattern = r"\b(" + "|".join(escaped) + r")\b"
        return re.compile(pattern, re.IGNORECASE)

    @staticmethod
    def _normalize_text(text: str) -> str:
        """Normalize text for comparison.

        Converts to lowercase and removes leading/trailing whitespace.
        Preserves internal punctuation for phrase matching.
        """
        return text.lower().strip()

    @staticmethod
    def _extract_words(text: str) -> list[str]:
        """Extract words from text, removing punctuation.

        Returns a list of lowercase words with punctuation stripped.
        """
        # Remove punctuation except hyphens within words
        cleaned = re.sub(r"[^\w\s-]", "", text.lower())
        return cleaned.split()

    def contains_interruption_word(self, text: str) -> bool:
        """Check if text contains any interruption keywords.

        Args:
            text: The transcribed user speech.

        Returns:
            True if any interruption word is found.
        """
        normalized = self._normalize_text(text)
        return bool(self._interruption_pattern.search(normalized))

    def is_backchannel_only(self, text: str) -> bool:
        """Check if text contains only backchannel words.

        The text must consist entirely of backchannel words/phrases
        with no additional content.

        Args:
            text: The transcribed user speech.

        Returns:
            True if text contains only backchannel content.
        """
        normalized = self._normalize_text(text)
        if not normalized:
            return False

        # Remove all backchannel matches from the text
        remaining = self._backchannel_pattern.sub("", normalized)
        # Remove any remaining punctuation and whitespace
        remaining = re.sub(r"[\s,.\-!?]+", "", remaining)
        # If nothing substantive remains, it's backchannel only
        return len(remaining) == 0

    def classify_transcript(
        self,
        text: str,
        agent_is_speaking: bool,
    ) -> BackchannelClassification:
        """Classify user speech for interruption handling.

        Args:
            text: The transcribed user speech.
            agent_is_speaking: Whether the agent is currently speaking or generating.

        Returns:
            - "ignore": Do not interrupt; agent continues speaking.
            - "interrupt": Stop the agent and process user input.
            - "respond": Agent is silent; treat as normal conversational input.
        """
        if not text or not text.strip():
            # Empty input - treat as potential interruption (let VAD decide)
            return "interrupt" if agent_is_speaking else "respond"

        if not agent_is_speaking:
            # Agent is silent - always respond to user input
            return "respond"

        # Agent is speaking - check for interrupt keywords first
        if self.contains_interruption_word(text):
            # Semantic interruption: "Yeah wait a second" should interrupt
            return "interrupt"

        # Check if it's backchannel-only
        if self.is_backchannel_only(text):
            return "ignore"

        # Substantive content that isn't just backchannel - interrupt
        return "interrupt"
