import pytest
from livekit.agents.voice.backchannel import (
    BackchannelConfig,
    BackchannelFilter,
    DEFAULT_BACKCHANNEL_WORDS,
    DEFAULT_INTERRUPTION_WORDS,
)

def test_default_config():
    config = BackchannelConfig()
    assert config.backchannel_words == DEFAULT_BACKCHANNEL_WORDS
    assert config.interruption_words == DEFAULT_INTERRUPTION_WORDS

def test_custom_config():
    config = BackchannelConfig(
        backchannel_words=("foo", "bar"),
        interruption_words=("stop", "halt")
    )
    assert config.backchannel_words == ("foo", "bar")
    assert config.interruption_words == ("stop", "halt")

def test_filter_initialization():
    filter = BackchannelFilter()
    assert filter.config.backchannel_words == DEFAULT_BACKCHANNEL_WORDS

def test_contains_interruption_word():
    filter = BackchannelFilter()
    
    # Direct matches
    assert filter.contains_interruption_word("stop")
    assert filter.contains_interruption_word("wait")
    assert filter.contains_interruption_word("hold on")
    
    # Case insensitivity
    assert filter.contains_interruption_word("STOP")
    assert filter.contains_interruption_word("Wait")
    
    # Within sentences
    assert filter.contains_interruption_word("please stop now")
    assert filter.contains_interruption_word("wait a minute")
    
    # No match
    assert not filter.contains_interruption_word("hello")
    assert not filter.contains_interruption_word("go ahead")

def test_is_backchannel_only():
    filter = BackchannelFilter()
    
    # Single words
    assert filter.is_backchannel_only("yeah")
    assert filter.is_backchannel_only("ok")
    assert filter.is_backchannel_only("hmm")
    
    # Multiple words
    assert filter.is_backchannel_only("yeah ok")
    assert filter.is_backchannel_only("uh huh yeah")
    
    # With punctuation
    assert filter.is_backchannel_only("yeah.")
    assert filter.is_backchannel_only("ok!")
    assert filter.is_backchannel_only("hmm...")
    
    # Not backchannel only
    assert not filter.is_backchannel_only("yeah but")
    assert not filter.is_backchannel_only("ok then")
    assert not filter.is_backchannel_only("hello")

def test_classify_transcript_agent_silent():
    filter = BackchannelFilter()
    # When agent is silent, everything should be "respond"
    assert filter.classify_transcript("yeah", agent_is_speaking=False) == "respond"
    assert filter.classify_transcript("stop", agent_is_speaking=False) == "respond"
    assert filter.classify_transcript("hello", agent_is_speaking=False) == "respond"

def test_classify_transcript_agent_speaking():
    filter = BackchannelFilter()
    
    # Backchannel only -> ignore
    assert filter.classify_transcript("yeah", agent_is_speaking=True) == "ignore"
    assert filter.classify_transcript("ok", agent_is_speaking=True) == "ignore"
    assert filter.classify_transcript("hmm", agent_is_speaking=True) == "ignore"
    
    # Interruption word -> interrupt
    assert filter.classify_transcript("stop", agent_is_speaking=True) == "interrupt"
    assert filter.classify_transcript("wait", agent_is_speaking=True) == "interrupt"
    
    # Semantic interruption (backchannel + interruption) -> interrupt
    assert filter.classify_transcript("yeah wait", agent_is_speaking=True) == "interrupt"
    assert filter.classify_transcript("ok stop", agent_is_speaking=True) == "interrupt"
    
    # Substantive content -> interrupt
    assert filter.classify_transcript("hello", agent_is_speaking=True) == "interrupt"
    assert filter.classify_transcript("I have a question", agent_is_speaking=True) == "interrupt"
    assert filter.classify_transcript("yeah but", agent_is_speaking=True) == "interrupt"

def test_empty_input():
    filter = BackchannelFilter()
    # Empty input should trigger interruption (to allow VAD to pause/interrupt)
    assert filter.classify_transcript("", agent_is_speaking=True) == "interrupt"
    assert filter.classify_transcript("   ", agent_is_speaking=True) == "interrupt"
    assert filter.classify_transcript("", agent_is_speaking=False) == "respond"
