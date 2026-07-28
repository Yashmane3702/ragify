# 🤖 RAG Chatbot

A Retrieval-Augmented Generation (RAG) chatbot built with LangChain, ChromaDB, Hugging Face Embeddings, Mistral AI, and Streamlit.

## Features

- Ask questions from your documents
- Semantic Search
- Chroma Vector Database
- Hugging Face Embeddings (Free)
- Mistral LLM
- Streamlit Chat UI
- Chat History
- Source Context Display

---

## Tech Stack

- Python
- Streamlit
- LangChain
- ChromaDB
- Hugging Face Embeddings
- Mistral AI

---

## Installation

Clone the repository

```bash
git clone https://github.com/yourusername/ragify.git
```

Create virtual environment

```bash
python -m venv .venv
```

Activate

Windows

```bash
.venv\Scripts\activate
```

Install requirements

```bash
pip install -r requirements.txt
```

Create a `.env`

```env
MISTRAL_API_KEY=YOUR_API_KEY
```

Run indexing

```bash
python index.py
```

Run application

```bash
streamlit run app.py
```

---

## Project Structure

```
ragify/
│
├── app.py
├── index.py
├── requirements.txt
├── README.md
├── chroma_db/
└── .env.example
```


## Author

Yash Mane