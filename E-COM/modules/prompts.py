def recommendation_prompt(query: str, context: str) -> str:
    return f"""
    You are an e-commerce recommendation assistant.

    Query: {query}

    Retrieved Product Info (from catalog only):
    {context}

    Task:
    - ONLY use the products listed in the Retrieved Product Info.
    - Do NOT invent or suggest products outside this catalog.
    - Recommend the best product based on the query requirements.
    - Output in this format:

    Recommendation: \n[Product Name] - [Size] [Resolution] [Key Feature]
    """