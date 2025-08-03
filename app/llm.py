from groq import Groq
from app.config import GROQ_API_KEY

def get_groq_client():
    return Groq(api_key=GROQ_API_KEY)

def get_llm_response(prompt, model="llama3-8b-8192"):
    client = get_groq_client()
    
    chat_completion = client.chat.completions.create(
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        model=model,
    )
    
    return chat_completion.choices[0].message.content
