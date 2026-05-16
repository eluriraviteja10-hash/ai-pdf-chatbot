# AI PDF Chatbot (RAG-based QA System)

An AI-powered PDF chatbot that allows users to upload PDF documents and retrieve relevant information using semantic similarity search and Retrieval-Augmented Generation (RAG) concepts.

## Features

- Upload PDF documents
- Extract text from PDFs
- Split documents into chunks
- Generate embeddings using HuggingFace Sentence Transformers
- Store embeddings in FAISS vector database
- Perform semantic similarity search
- Retrieve relevant answers from uploaded PDFs
- Interactive Streamlit web interface

---

## Tech Stack

- Python
- Streamlit
- LangChain
- FAISS
- HuggingFace Sentence Transformers
- PyPDF

---

## Project Workflow

```text
PDF Upload
   ↓
Text Extraction
   ↓
Chunking
   ↓
Embeddings Generation
   ↓
FAISS Vector Storage
   ↓
Semantic Similarity Search
   ↓
Relevant Answer Retrieval
