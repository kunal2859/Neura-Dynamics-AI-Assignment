import pytest
from unittest.mock import Mock, patch, mock_open
import numpy as np
from app.pdf_ingest import ingest_pdf_to_qdrant, get_relevant_chunks


class TestPDFIngestion:
    @patch('app.pdf_ingest.PdfReader')
    @patch('builtins.open', new_callable=mock_open)
    @patch('app.pdf_ingest.get_embedding_model')
    @patch('app.pdf_ingest.get_qdrant')
    def test_ingest_pdf_to_qdrant(self, mock_qdrant, mock_embedding_model, mock_file, mock_pdf_reader):
        mock_page = Mock()
        mock_page.extract_text.return_value = "This is a sample text from PDF page."
        mock_reader = Mock()
        mock_reader.pages = [mock_page, mock_page]
        mock_pdf_reader.return_value = mock_reader
        mock_model = Mock()
        mock_embeddings = np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])
        mock_model.encode.return_value = mock_embeddings
        mock_embedding_model.return_value = mock_model
        mock_client = Mock()
        mock_qdrant.return_value = mock_client

        ingest_pdf_to_qdrant("test.pdf")
        mock_pdf_reader.assert_called_once()
        mock_client.recreate_collection.assert_called_once()
        mock_client.upsert.assert_called()
    
    @patch('app.pdf_ingest.get_qdrant')
    @patch('app.pdf_ingest.get_embedding_model')
    def test_get_relevant_chunks(self, mock_embedding_model, mock_qdrant):
        mock_model = Mock()
        mock_model.encode.return_value = np.array([[0.1, 0.2, 0.3]])
        mock_embedding_model.return_value = mock_model
        mock_hit = Mock()
        mock_hit.payload = {"text": "This is a relevant chunk of text."}
        mock_client = Mock()
        mock_client.search.return_value = [mock_hit]
        mock_qdrant.return_value = mock_client

        result = get_relevant_chunks("test query", top_k=1)
        assert len(result) == 1
        assert result[0] == "This is a relevant chunk of text."
        mock_client.search.assert_called_once()
    
    @patch('app.pdf_ingest.get_qdrant')
    @patch('app.pdf_ingest.get_embedding_model')
    def test_get_relevant_chunks_empty_result(self, mock_embedding_model, mock_qdrant):
        mock_model = Mock()
        mock_model.encode.return_value = np.array([[0.1, 0.2, 0.3]])
        mock_embedding_model.return_value = mock_model
        mock_client = Mock()
        mock_client.search.return_value = []
        mock_qdrant.return_value = mock_client

        result = get_relevant_chunks("test query")
        assert len(result) == 0
        assert result == []
    
    @patch('app.pdf_ingest.get_qdrant')
    @patch('app.pdf_ingest.get_embedding_model')
    def test_get_relevant_chunks_multiple_results(self, mock_embedding_model, mock_qdrant):
        mock_model = Mock()
        mock_model.encode.return_value = np.array([[0.1, 0.2, 0.3]])
        mock_embedding_model.return_value = mock_model
        mock_hits = []
        for i in range(3):
            hit = Mock()
            hit.payload = {"text": f"Relevant chunk {i+1}"}
            mock_hits.append(hit)
        
        mock_client = Mock()
        mock_client.search.return_value = mock_hits
        mock_qdrant.return_value = mock_client

        result = get_relevant_chunks("test query", top_k=3)
        assert len(result) == 3
        assert "Relevant chunk 1" in result
        assert "Relevant chunk 2" in result
        assert "Relevant chunk 3" in result


if __name__ == "__main__":
    pytest.main([__file__])
