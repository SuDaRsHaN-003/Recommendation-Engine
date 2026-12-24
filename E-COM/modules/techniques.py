"""
rag_strategies/techniques.py
Same as the techniques.py but with minor changes 
Includes token/penalty enforcement and post-processing.
"""

def _invoke_with_limits(llm, prompt, max_tokens=500, presence_penalty=0.9, frequency_penalty=0.8):
    
    response = llm.invoke(
        prompt,
        max_tokens=max_tokens,
        presence_penalty=presence_penalty,
        frequency_penalty=frequency_penalty,
        # stop=["\n\n", "END"]  # optional stop sequences
    )
    if isinstance(response, str):
        return response
    return response.content

def stuff(llm, query, docs):
    context = "\n".join([doc.page_content for doc in docs])
    prompt = f"Answer the Question based on the given context:\n{context}\n\nQuery: {query}\nAnswer:\n"
    return _invoke_with_limits(llm, prompt)


def map_reduce(llm, query, docs):
    partials = []
    for doc in docs:
        prompt = f"Answer the question based on this context:\n{doc.page_content}\n\nQuestion: {query}\nAnswer:"
        resp = _invoke_with_limits(llm, prompt)
        partials.append(resp)

    combined_context = "\n".join(partials)
    final_prompt = f"Combine and summarize the following partial answers into a single coherent answer:\n{combined_context}\n\nQuestion: {query}\nFinal Answer:"
    return _invoke_with_limits(llm, final_prompt)


def refine(llm, query, docs):
    prompt = f"Answer the question based on this context:\n{docs[0].page_content}\n\nQuestion: {query}\nAnswer:"
    answer = _invoke_with_limits(llm, prompt)

    for doc in docs[1:]:
        refine_prompt = f"Here is the current answer:\n{answer}\n\nRefine it using this new context:\n{doc.page_content}\n\nQuestion: {query}\nRefined Answer:"
        answer = _invoke_with_limits(llm, refine_prompt)

    return answer