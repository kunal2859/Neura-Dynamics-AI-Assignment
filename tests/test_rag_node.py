import pytest
from unittest.mock import Mock, patch
from app.rag_node import rag_node

class TestRAGNode:
    @patch('app.rag_node.get_llm_response')
    @patch('app.rag_node.get_relevant_chunks')
    def test_rag_node_success(self, mock_get_chunks, mock_llm):
        mock_get_chunks.return_value = [
            "Artificial Intelligence is a branch of computer science.",
            "Machine learning is a subset of AI that enables computers to learn.",
            "Deep learning uses neural networks with multiple layers."
        ]

        mock_llm.return_value = "AI is a field of computer science focused on creating intelligent machines."
        
        state = {"user_query": "What is artificial intelligence?"}
        result = rag_node(state)

        assert result["rag_result"] == "AI is a field of computer science focused on creating intelligent machines."
        assert result["final_output"] == "AI is a field of computer science focused on creating intelligent machines."
        mock_get_chunks.assert_called_once_with("What is artificial intelligence?", top_k=4)
        mock_llm.assert_called_once()
    
    @patch('app.rag_node.get_llm_response')
    @patch('app.rag_node.get_relevant_chunks')
    def test_rag_node_no_relevant_chunks(self, mock_get_chunks, mock_llm):
        mock_get_chunks.return_value = []
        mock_llm.return_value = "Not found"
        
        state = {"user_query": "What is quantum computing?"}
        result = rag_node(state)

        assert result["rag_result"] == "Not found"
        assert result["final_output"] == "Not found"
        mock_llm.assert_called_once()
    
    @patch('app.rag_node.get_llm_response')
    @patch('app.rag_node.get_relevant_chunks')
    def test_rag_node_context_formatting(self, mock_get_chunks, mock_llm):
        mock_get_chunks.return_value = [
            "First chunk about AI",
            "Second chunk about machine learning"
        ]
        
        mock_llm.return_value = "Combined response about AI and ML"
        
        state = {"user_query": "Tell me about AI and ML"}
        rag_node(state)
        call_args = mock_llm.call_args[0][0]
        assert "Context:" in call_args
        assert "First chunk about AI" in call_args
        assert "Second chunk about machine learning" in call_args
        assert "Tell me about AI and ML" in call_args
    
    @patch('app.rag_node.get_llm_response')
    @patch('app.rag_node.get_relevant_chunks')
    def test_rag_node_single_chunk(self, mock_get_chunks, mock_llm):
        mock_get_chunks.return_value = ["Machine learning is a method of data analysis."]
        mock_llm.return_value = "Machine learning analyzes data to find patterns."
        
        state = {"user_query": "What is machine learning?"}
        result = rag_node(state)
        
        assert result["final_output"] == "Machine learning analyzes data to find patterns."
        mock_get_chunks.assert_called_once_with("What is machine learning?", top_k=4)
    
    @patch('app.rag_node.get_llm_response')
    @patch('app.rag_node.get_relevant_chunks')
    def test_rag_node_llm_error_handling(self, mock_get_chunks, mock_llm):
        mock_get_chunks.return_value = ["Some context"]
        mock_llm.side_effect = Exception("LLM API Error")
        state = {"user_query": "Test query"}
        result = rag_node(state)
        assert "final_output" in result
        assert "technical issue" in result["final_output"] or "error" in result["final_output"].lower()

    @patch('app.rag_node.get_llm_response')
    @patch('app.rag_node.get_relevant_chunks')
    def test_rag_node_retrieval_error_handling(self, mock_get_chunks, mock_llm):
        mock_get_chunks.side_effect = Exception("Vector DB Error")
        mock_llm.return_value = "Fallback response based on empty context"
        
        state = {"user_query": "Test query"}
        result = rag_node(state)
        assert "final_output" in result
        assert result["final_output"] == "Fallback response based on empty context"
        mock_llm.assert_called_once()

    def test_rag_node_state_preservation(self):
        with patch('app.rag_node.get_relevant_chunks') as mock_chunks, \
             patch('app.rag_node.get_llm_response') as mock_llm:
            
            mock_chunks.return_value = ["Test context"]
            mock_llm.return_value = "Test response"
            
            original_state = {
                "user_query": "Test query",
                "route": "document",
                "some_other_data": "preserved"
            }
            
            result = rag_node(original_state.copy())
            
            assert result["user_query"] == "Test query"
            assert result["route"] == "document"
            assert result["some_other_data"] == "preserved"
            assert result["rag_result"] == "Test response"
            assert result["final_output"] == "Test response"

if __name__ == "__main__":
    pytest.main([__file__])
