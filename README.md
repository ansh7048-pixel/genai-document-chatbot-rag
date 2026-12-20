# GenAI Document Chatbot (RAG) - Academic / Practice Project

> Complex trending-topic practice project for learning Generative AI. Answers are grounded in uploaded/sample documents; verify important information.

## Overview
A Retrieval-Augmented Generation (RAG) chatbot that answers questions from PDFs/documents by retrieving relevant chunks and generating answers with citations.

## Problem
LLMs hallucinate and do not know private documents. RAG grounds answers in retrieved source text, improving accuracy and traceability.

## Features
- PDF/text ingestion and chunking with overlap
- Embedding generation and vector storage (FAISS/Chroma)
- Semantic search for top-k relevant chunks
- LLM answer generation with source citations
- Chat UI concept with document upload
- Evaluation: retrieval hit rate and answer faithfulness checks

## Tech stack
Python, LangChain concepts, sentence-transformers/OpenAI embeddings concepts, FAISS or ChromaDB, FastAPI, React/Streamlit

## Architecture
Documents -> chunking -> embeddings -> vector DB. Question -> query embedding -> top-k retrieval -> prompt with context -> LLM -> answer with citations. rag_pipeline.py sketches the chunking/retrieval flow.

## Setup
1. Clone the repository.
2. Run the starter chunking demo: python rag_pipeline.py
3. For the full version: pip install langchain faiss-cpu sentence-transformers fastapi, add your LLM API key as an environment variable, and index sample PDFs.

## Future scope
- Hybrid search (BM25 + vectors) and re-ranking
- Multi-document collections with access control
- Evaluation dashboard with RAGAS-style metrics
