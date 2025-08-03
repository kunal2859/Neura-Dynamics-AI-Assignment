import requests
from app.config import OPENWEATHER_API_KEY
from app.llm import get_llm_response

def extract_city_with_llm(query):
    try:
        prompt = f"""
Task: Extract city name only.
Query: "{query}"
Rules:
- Output format: [CITY_NAME]
- Maximum 2 words
- No explanation
- No additional text

Output:"""
        
        response = get_llm_response(prompt).strip()
        if '[' in response and ']' in response:
            start = response.find('[') + 1
            end = response.find(']')
            city = response[start:end].strip()
        else:
            city = response.split('\n')[0].strip()
            
        city = city.strip('[](),.:;"\'')
        city = city.title()
        
        return city
        
    except Exception as e:
        print(f"[WEATHER ERROR] LLM city extraction failed: {e}, using fallback")
        return query.strip().title()

def extract_city_from_query(query):
    return extract_city_with_llm(query)

def get_weather(city_query):
    city_name = extract_city_with_llm(city_query)
    
    url = "https://api.openweathermap.org/data/2.5/weather"
    params = {'q': city_name, 'appid': OPENWEATHER_API_KEY, 'units': 'metric'}
    
    try:
        response = requests.get(url, params=params)
        response.raise_for_status()
        data = response.json()
        return (
            f"Weather for {data['name']}: {data['weather'][0]['description']}, "
            f"{data['main']['temp']}°C, Humidity: {data['main']['humidity']}%"
        )
    except requests.exceptions.HTTPError as e:
        if response.status_code == 404:
            return f"Sorry, I couldn't find weather data for '{city_name}'. Please check the city name."
        else:
            return f"Error fetching weather data: {e}"
    except Exception as e:
        return f"Unexpected error: {e}"

def weather_node(state):
    answer = get_weather(state["user_query"])
    state["weather_result"] = answer
    state["final_output"] = answer
    return state
