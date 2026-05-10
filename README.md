# 🩺 MediSense — AI Health Information Assistant

A production-style RAG (Retrieval-Augmented Generation) chatbot that answers
health questions using a curated knowledge base from NHS, Healthline, and Mayo Clinic.

![Python](https://img.shields.io/badge/Python-3.11-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-1.x-red)
![LLM](https://img.shields.io/badge/LLM-Llama%203.3%2070B-green)
![Vector DB](https://img.shields.io/badge/VectorDB-ChromaDB-orange)

## Architecture

User Query → Embed (sentence-transformers) → ChromaDB Retrieval →
Prompt Assembly → Llama 3.3 70B (Groq) → Cited Answer

## Tech Stack

| Component | Tool |
|---|---|
| Web scraping | requests + BeautifulSoup4 |
| Text chunking | Custom sentence-window chunker |
| Embeddings | sentence-transformers (all-MiniLM-L6-v2) |
| Vector store | ChromaDB |
| LLM | Llama 3.3 70B via Groq API |
| Orchestration | Custom RAG pipeline |
| UI | Streamlit |

## Features

- Semantic search over 800+ medical text chunks
- Multi-turn conversation with memory
- Source citations (NHS, Healthline, Mayo Clinic)
- Relevance threshold filtering
- Medical disclaimer on every response
- Quick-topic sidebar buttons
- Sources panel updates per query

## Setup

1. Clone the repo
   git clone https://github.com/YOUR_USERNAME/MediSense.git

2. Create virtual environment
   python -m venv venv
   venv\Scripts\activate  (Windows)

3. Install dependencies
   pip install -r requirements.txt

4. Set up API keys
   Copy .env.example to .env and add your keys

5. Run the scraper and embedder
   python main.py

6. Launch the app
   streamlit run app.py

## Knowledge Base

- 10 health topics: fever, headache, cold, back pain, anxiety,
  dehydration, food poisoning, acne, sleep, diabetes, pregnancy
- 3 trusted sources: NHS, Healthline, Mayo Clinic
- 803 text chunks with sentence-window overlap