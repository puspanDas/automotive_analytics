def parse_llm_response(raw_text):
    """Cleans up the LLM response if needed."""
    if not raw_text:
        return "Error: Received empty response from the AI model."
    # For now, we just pass it through, but we could extract code blocks here.
    return raw_text.strip()
