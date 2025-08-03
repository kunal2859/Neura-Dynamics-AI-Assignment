import pytest
from unittest.mock import patch
from app.decision_node import decision_node

class TestDecisionNode:
    @patch('app.decision_node.get_llm_response')
    def test_weather_query_classification(self, mock_llm):
        mock_llm.return_value = "This is a weather query."
        
        state = {"user_query": "What's the weather in London?"}
        result = decision_node(state)
        
        assert result["route"] == "weather"
        mock_llm.assert_called_once()
    
    @patch('app.decision_node.get_llm_response')
    def test_document_query_classification(self, mock_llm):
        mock_llm.return_value = "This is a document query."
        
        state = {"user_query": "What does chapter 3 discuss?"}
        result = decision_node(state)
        
        assert result["route"] == "document"
        mock_llm.assert_called_once()
    
    @patch('app.decision_node.get_llm_response')
    def test_weather_keyword_detection(self, mock_llm):
        mock_llm.return_value = "weather classification result"
        
        weather_queries = [
            "Tell me the weather in Paris",
            "What's the temperature outside?",
            "Is it humid in Mumbai?",
            "Weather forecast for tomorrow"
        ]
        
        for query in weather_queries:
            state = {"user_query": query}
            result = decision_node(state)
            assert result["route"] == "weather", f"Failed for query: {query}"
    
    @patch('app.decision_node.get_llm_response')
    def test_document_query_detection(self, mock_llm):
        mock_llm.return_value = "document classification result"
        
        document_queries = [
            "Summarize the main points",
            "What does section 2 say?",
            "Find information about artificial intelligence",
            "Explain the methodology"
        ]
        
        for query in document_queries:
            state = {"user_query": query}
            result = decision_node(state)
            assert result["route"] == "document", f"Failed for query: {query}"
    
    @patch('app.decision_node.get_llm_response')
    def test_ambiguous_query_handling(self, mock_llm):
        mock_llm.return_value = "ambiguous query"
        
        state = {"user_query": "Tell me something interesting"}
        result = decision_node(state)
        assert result["route"] == "document"
    
    @patch('app.decision_node.get_llm_response')
    def test_llm_error_handling(self, mock_llm):
        mock_llm.side_effect = Exception("LLM API Error")
        
        state = {"user_query": "What's the weather?"}
        try:
            result = decision_node(state)
            assert "route" in result
        except Exception:
            pytest.fail("Decision node should handle LLM errors gracefully")
    
    def test_state_preservation(self):
        with patch('app.decision_node.get_llm_response') as mock_llm:
            mock_llm.return_value = "weather"
            
            original_state = {
                "user_query": "Weather in Tokyo",
                "some_other_key": "some_value"
            }
            
            result = decision_node(original_state.copy())
            assert result["user_query"] == "Weather in Tokyo"
            assert result["some_other_key"] == "some_value"
            assert result["route"] in ["weather", "document"]

if __name__ == "__main__":
    pytest.main([__file__])
