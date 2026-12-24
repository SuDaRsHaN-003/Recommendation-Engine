"""
Docstring for rag_strategies.techniques
The techniques.py contains 3 different functions ,namely

1) stuff - concatenates all the context and transmits them at once
2) map_reduce - Content is split into batches and combined before transmission
3) refine - Content will iteratively updated based on the chunks created from source material

With each being a seperate technique for producing it's own variant of the Answer for the user's query
"""
def stuff(llm,query,docs):
    context = "\n".join([doc.page_content for doc in docs])
    prompt = f"Answer the Question based on the given context:\n{context}\n\nQuery: {query}\nAnswer:\n"
    return llm.invoke(prompt).content

def map_reduce(llm,query,docs):
    partials = []
    for doc in docs:
        context = doc.page_content
        prompt = f"Answer the question based on this context:\n{context}\n\nQuestion: {query}\nAnswer:"
        resp = llm.invoke(prompt)
        partials.append(resp.content)

    combined_context = "\n".join(partials)
    final_prompt = f"Combine and summarize the following partial answers into a single coherent answer:\n{combined_context}\n\nQuestion: {query}\nFinal Answer:"
    final_resp = llm.invoke(final_prompt)
    return final_resp.content

def refine(llm, query, docs):
    context = docs[0].page_content
    prompt = f"Answer the question based on this context:\n{context}\n\nQuestion: {query}\nAnswer:"
    answer = llm.invoke(prompt).content

    for doc in docs[1:]:
        context = doc.page_content
        refine_prompt = f"Here is the current answer:\n{answer}\n\nRefine it using this new context:\n{context}\n\nQuestion: {query}\nRefined Answer:"
        answer = llm.invoke(refine_prompt).content

    return answer