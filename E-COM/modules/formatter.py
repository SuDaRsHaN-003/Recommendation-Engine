import json

def format_response(raw_response: str) -> str:
    """
    Lightweight formatter: just indent and polish the LLM output.
    """
    return f"\nLLM RECOMMENDATION:\n    {raw_response.strip()}\n"