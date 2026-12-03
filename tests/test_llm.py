from mediquery.llm import content_to_text, friendly_error


def test_content_blocks_are_flattened():
    blocks = [{"type": "thinking", "thinking": "x"}, {"type": "text", "text": "hello"}]
    assert content_to_text(blocks) == "hello"
    assert content_to_text("plain") == "plain"


def test_errors_are_readable_and_hide_the_key():
    assert "rate limit" in friendly_error(Exception("429 RESOURCE_EXHAUSTED"), "m")
    assert "API key" in friendly_error(Exception("API key not valid"), "m")
    assert "SECRET123" not in friendly_error(Exception("boom SECRET123"), "m", "SECRET123")
