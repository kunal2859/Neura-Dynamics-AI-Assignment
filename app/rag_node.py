from app.pdf_ingest import get_relevant_chunks
from app.llm import get_llm_response

def rag_node(state):
    try:
        try:
            context_chunks = get_relevant_chunks(state["user_query"], top_k=4)
        except Exception as e:
            print(f"[RAG ERROR] Chunk retrieval failed: {e}, using empty context")
            context_chunks = []
        
        context = "\n---\n".join(context_chunks) if context_chunks else "No relevant context found."
        
        prompt = (
            f"Use the following context to answer the question. If not found, say 'Not found'.\n"
            f"Context:\n{context}\n"
            f"Question: {state['user_query']}\nAnswer:"
        )
        
        try:
            answer = get_llm_response(prompt)
        except Exception as e:
            print(f"[RAG ERROR] LLM failed: {e}, using fallback response")
            answer = "I apologize, but I'm unable to process your request at the moment due to a technical issue."
        
        state["rag_result"] = answer
        state["final_output"] = answer
        
    except Exception as e:
        print(f"[RAG ERROR] Unexpected error in RAG node: {e}")
        state["rag_result"] = "An error occurred while processing your document query."
        state["final_output"] = "An error occurred while processing your document query."
    
    return state
