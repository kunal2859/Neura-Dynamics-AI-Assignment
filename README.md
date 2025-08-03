# AI Engineer Assignment - LangGraph Weather & RAG Pipeline

An agentic AI pipeline using LangChain, LangGraph, and LangSmith that intelligently routes queries between weather API calls and document-based RAG responses.

## Features

- **Agentic Decision Making**: LangGraph automatically routes queries to weather API or RAG system
- **Weather Integration**: Real-time weather data from OpenWeatherMap API
- **RAG System**: Document Q&A using PDF ingestion, embeddings, and vector search
- **LLM Evaluation**: Comprehensive response evaluation using LangSmith with Groq LLM
- **Clean Architecture**: Modular, testable code with proper separation of concerns
- **Interactive UI**: Streamlit chat interface with real-time evaluation metrics

## Architecture

User Query → Decision Node → Weather Node OR RAG Node → LLM Processing → Response + Evaluation


## Prerequisites

- Python 3.8+
- API Keys for:
  - Groq API (free tier available)
  - OpenWeatherMap API (free tier available)
  - Qdrant Cloud (free tier available)
  - LangSmith API (free tier available)

## Setup Instructions

### 1. Clone Repository
git clone <your-github-repo-url>
cd Neura Dynamics AI-Assignment

### 2. Create Virtual Environment
python -m venv venv
source venv/bin/activate # On Windows: venv\Scripts\activate

### 3. Install Dependencies
pip install -r requirements.txt

### 4. Set Up API Keys

Create a `.env` file in the project root:
OPENWEATHER_API_KEY=your_openweather_api_key
GROQ_API_KEY=your_groq_api_key
QDRANT_URL=your_qdrant_cluster_url
QDRANT_API_KEY=your_qdrant_api_key
LANGSMITH_API_KEY=your_langsmith_api_key

#### Getting API Keys:

**Groq API:**
- Sign up at [console.groq.com](https://console.groq.com)
- Navigate to API Keys and create a new key

**OpenWeatherMap:**
- Sign up at [openweathermap.org](https://openweathermap.org/api)
- Get your free API key (60 calls/minute limit)

**Qdrant Cloud:**
- Sign up at [cloud.qdrant.io](https://cloud.qdrant.io)
- Create a cluster and get URL + API key

**LangSmith:**
- Sign up at [smith.langchain.com](https://smith.langchain.com)
- Generate API key in Settings

### 5. Run the Application
streamlit run app/streamlit_app.py

## Running Tests
pytest tests/ -v

## Usage Examples

### Weather Queries:
- "What's the weather in London?"
- "Tell me the temperature in Tokyo"
- "How's the humidity in New York?"

### Document Queries:
- Upload a PDF first, then ask:
- "Summarize the main points"
- "What does section 2 discuss?"
- "Find information about [topic]"

## Implementation Details

### LangGraph Agentic Flow:
1. **Decision Node**: Uses Groq LLM to classify query intent
2. **Weather Node**: Extracts city name and calls OpenWeatherMap API
3. **RAG Node**: Performs vector search and generates context-aware responses
4. **Evaluation**: Real-time scoring using multiple Groq-based evaluators

### Vector Database:
- Uses Qdrant for storing document embeddings
- Free `all-MiniLM-L6-v2` model for embeddings
- Automatic PDF chunking and ingestion

### Evaluation Metrics:
- **Correctness**: LLM-based assessment of response accuracy
- **Helpfulness**: Quality and usefulness of the response
- **Routing**: Accuracy of agentic decision-making

## LangSmith Integration

All interactions are logged to LangSmith with:
- Input/output pairs
- Evaluation scores
- Routing decisions
- Performance metrics

## Project Structure

- `app/`: Main application modules
  - `workflow_graph.py`: LangGraph pipeline definition
  - `decision_node.py`: Intent classification logic
  - `weather.py`: Weather API integration
  - `rag_node.py`: Document Q&A functionality
  - `evaluation.py`: LangSmith evaluation system
- `tests/`: Unit tests for all components
- `requirements.txt`: Python dependencies

## Troubleshooting

**ModuleNotFoundError**: Ensure you have `__init__.py` in all directories and run from project root

**API Errors**: Verify all API keys are correctly set in `.env` file

**Qdrant Connection**: Check that your Qdrant cluster is running and accessible

## Performance

- Supports concurrent weather and document queries
- Real-time evaluation with <2s response time
- Scalable vector search with 1GB free Qdrant storage
