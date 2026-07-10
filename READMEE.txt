# 📄 PDF RAG Chatbot

A Retrieval-Augmented Generation (RAG) chatbot that lets you upload any PDF — a book, lecture notes, a report — and ask questions about it in natural language. The assistant answers strictly from the content of the uploaded document and explicitly says when information isn't available, instead of making things up.

##  Features

- **Upload any PDF** through a simple web interface
- **Ask questions in natural language** and get grounded answers
- **Source citations** — every answer shows which page(s) it was drawn from
- **Hallucination-resistant** — the assistant is instructed to say "not available in the document" rather than invent an answer
- **Fast local vector search** powered by FAISS
- **Chat history** persisted during the session, with a one-click reset

##  Architecture

```
PDF → PyPDFLoader → RecursiveCharacterTextSplitter → Embeddings (Gemini)
                                                            │
                                                            ▼
                                                      FAISS Vector Store
                                                            │
User question ──────────────────────────────► Retriever (top-k chunks)
                                                            │
                                                            ▼
                                              Gemini LLM + custom prompt
                                                            │
                                                            ▼
                                                  Grounded answer + sources
```

The pipeline follows the standard RAG flow:

1. **Load** — the PDF is parsed page by page
2. **Split** — pages are broken into overlapping ~1000-character chunks
3. **Embed** — each chunk is converted into a vector using Google's Gemini embedding model
4. **Store** — vectors are indexed in FAISS for fast similarity search
5. **Retrieve** — the top 4 most relevant chunks are fetched for each question
6. **Generate** — the retrieved chunks and the question are passed to a Gemini chat model, constrained by a prompt that forbids answering outside the given context

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| Orchestration | [LangChain](https://www.langchain.com/) |
| Vector store | [FAISS](https://github.com/facebookresearch/faiss) |
| LLM & Embeddings | [Google Gemini API](https://ai.google.dev/) |
| UI | [Streamlit](https://streamlit.io/) |
| PDF parsing | [pypdf](https://pypdf.readthedocs.io/) |

##  Project Structure

```
pdf-rag-chatbot/
├── app.py              # Streamlit web app (main entry point)
├── ingest.py           # CLI script: load a PDF and build its vector store
├── chat.py             # CLI script: ask questions from the terminal (for testing)
├── requirements.txt    # Python dependencies
├── .env.example        # Environment variable template
├── data/                # Place PDF files here for use with ingest.py
└── vectorstore/         # FAISS indexes are saved here after ingestion
```

##  Getting Started

### 1. Clone and set up a virtual environment

```bash
git clone <your-repo-url>
cd pdf-rag-chatbot

python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure your API key

Get a free Gemini API key from [Google AI Studio](https://aistudio.google.com/app/apikey), then create a `.env` file in the project root:

```
GOOGLE_API_KEY=your_google_api_key_here
```

### 4. (Optional) Test the pipeline from the terminal

```bash
# Ingest a PDF into a vector store
python ingest.py data/example.pdf

# Ask questions about it in the terminal
python chat.py example
```

### 5. Run the web app

```bash
streamlit run app.py
```

Open the URL shown in the terminal (usually `http://localhost:8501`), upload a PDF from the sidebar, and start asking questions.

## 🔭 Future Developments

- [ ] Support uploading and querying multiple PDFs at once
- [ ] Add conversational memory so follow-up questions retain context
- [ ] Stream responses token-by-token for a snappier UI
- [ ] Deploy to Streamlit Community Cloud for a live public demo
- [ ] Add evaluation metrics (retrieval precision/recall on a test set of Q&A pairs)

## 📄 License

This project is open source and available for personal and educational use.
