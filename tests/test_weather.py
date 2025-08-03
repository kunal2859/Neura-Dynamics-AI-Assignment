import pytest
from unittest.mock import Mock, patch
from app.weather import get_weather, extract_city_from_query, weather_node, extract_city_with_llm

class TestCityExtraction:
    
    def test_extract_city_basic_patterns(self):
        assert extract_city_from_query("What's the weather in London?") == "London"
        assert extract_city_from_query("Tell me the weather for Paris") == "Paris"
        assert extract_city_from_query("How's the temperature in New York") == "New York"
        assert extract_city_from_query("Weather conditions in Tokyo today") == "Tokyo"
    
    def test_extract_city_complex_patterns(self):
        assert extract_city_from_query("I want to know the weather in Berlin right now") == "Berlin"
        assert extract_city_from_query("Can you check weather for Mumbai?") == "Mumbai"
        assert extract_city_from_query("What are the conditions at Sydney?") == "Sydney"
    
    def test_extract_city_fallback(self):
        assert extract_city_from_query("London") == "London"
        assert extract_city_from_query("chicago") == "Chicago"

class TestWeatherAPI:
    
    @patch('app.weather.requests.get')
    def test_get_weather_success(self, mock_get):
        mock_response = Mock()
        mock_response.json.return_value = {
            "name": "London",
            "weather": [{"description": "clear sky"}],
            "main": {"temp": 20.5, "humidity": 65}
        }
        mock_response.raise_for_status.return_value = None
        mock_get.return_value = mock_response
        
        result = get_weather("What's the weather in London?")
        
        assert "London" in result
        assert "clear sky" in result
        assert "20.5°C" in result
        assert "65%" in result
        mock_get.assert_called_once()
    
    @patch('app.weather.requests.get')
    def test_get_weather_city_not_found(self, mock_get):
        mock_response = Mock()
        mock_response.status_code = 404
        mock_response.raise_for_status.side_effect = Exception("404 Client Error")
        mock_get.return_value = mock_response
        
        result = get_weather("Weather in InvalidCityName123")
        
        assert "couldn't find weather data" in result.lower() or "error" in result.lower()
    
    @patch('app.weather.requests.get')
    def test_get_weather_api_error(self, mock_get):
        mock_response = Mock()
        mock_response.status_code = 500
        mock_response.raise_for_status.side_effect = Exception("500 Server Error")
        mock_get.return_value = mock_response
        
        result = get_weather("Weather in London")
        
        assert "error" in result.lower()
        
    @patch('app.weather.get_llm_response')
    def test_extract_city_fallback(self, mock_llm):
        mock_llm.return_value = "Chicago"
        result = extract_city_with_llm("chicago weather")
        assert result == "Chicago"  
        mock_llm.return_value = "London"
        result = extract_city_with_llm("london")
        assert result == "London"  
    
    @patch('app.weather.get_weather')
    def test_weather_node(self, mock_get_weather):
        mock_get_weather.return_value = "Weather for London: clear sky, 20°C, Humidity: 65%"
        
        state = {"user_query": "What's the weather in London?"}
        result = weather_node(state)
        
        assert result["weather_result"] == "Weather for London: clear sky, 20°C, Humidity: 65%"
        assert result["final_output"] == "Weather for London: clear sky, 20°C, Humidity: 65%"
        mock_get_weather.assert_called_once_with("What's the weather in London?")

if __name__ == "__main__":
    pytest.main([__file__])
