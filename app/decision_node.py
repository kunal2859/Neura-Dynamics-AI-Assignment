from app.llm import get_llm_response

def decision_node(state):
    try:
        prompt = (
            "Classify the following query as 'weather' or 'document':\n"
            f"{state['user_query']}\n"
            "Your answer: "
        )
        decision = get_llm_response(prompt).strip().lower()
        if "weather" in decision:
            state["route"] = "weather"
        else:
            state["route"] = "document"
    except Exception as e:
        print(f"[DECISION ERROR] LLM failed: {e}, using fallback classification")
        query_lower = state['user_query'].lower()
        weather_keywords = ["weather", "temperature", "humidity", "forecast", "climate"]
        if any(keyword in query_lower for keyword in weather_keywords):
            state["route"] = "weather"
        else:
            state["route"] = "document"
    
    return state
