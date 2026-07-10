import os
import tempfile
import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS

load_dotenv()

st.set_page_config(page_title="PDF RAG Chatbot", page_icon="📄", layout="wide")

EMBEDDING_MODEL = "models/gemini-embedding-001"
CHAT_MODEL = "gemini-flash-latest"

PROMPT_TEMPLATE = """You are a helpful assistant that answers questions based only on the
provided document context. Use ONLY the context below to answer the question.
If the answer is not contained in the context, clearly say "This information
is not available in the document" and do not make anything up.

Context:
{context}

Question: {question}

Answer:"""


def format_docs(docs) -> str:
    """Join retrieved chunks into a single context string."""
    return "\n\n".join(doc.page_content for doc in docs)


@st.cache_resource(show_spinner=False)
def process_pdf(file_bytes: bytes, file_name: str):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name

    loader = PyPDFLoader(tmp_path)
    pages = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(pages)

    embeddings = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)
    vectorstore = FAISS.from_documents(chunks, embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

    llm = ChatGoogleGenerativeAI(model=CHAT_MODEL, temperature=0.2)

    os.remove(tmp_path)
    return retriever, llm, len(pages), len(chunks)


def extract_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
        return "".join(parts)
    return str(content)


def answer_question(question: str, retriever, llm):
    """Retrieve relevant chunks, build the prompt, and call the LLM."""
    docs = retriever.invoke(question)
    context = format_docs(docs)
    prompt = PROMPT_TEMPLATE.format(context=context, question=question)
    response = llm.invoke(prompt)
    return extract_text(response.content), docs


def main():
    st.title("📄 Chat with your PDF")
    st.caption("Upload any PDF (book, lecture notes, CV) and ask questions about it")

    if not os.getenv("GOOGLE_API_KEY"):
        st.error("Set GOOGLE_API_KEY in your .env file first for the app to work.")
        st.stop()

    # Sidebar: file upload
    with st.sidebar:
        st.header("Upload a document")
        uploaded_file = st.file_uploader("Choose a PDF file", type=["pdf"])

        if st.button("🗑️ Clear chat"):
            st.session_state.messages = []
            st.rerun()

    if "messages" not in st.session_state:
        st.session_state.messages = []

    if uploaded_file is None:
        st.info("Upload a PDF from the sidebar to get started.")
        return

    file_bytes = uploaded_file.getvalue()

    with st.spinner("Processing the file... (loading + splitting + embeddings)"):
        retriever, llm, num_pages, num_chunks = process_pdf(file_bytes, uploaded_file.name)

    st.sidebar.success(f"Done! {num_pages} pages, {num_chunks} chunks")

    # Render chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # New question
    question = st.chat_input("Ask anything about the document...")
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                answer, docs = answer_question(question, retriever, llm)

                st.markdown(answer)

                pages_used = sorted({doc.metadata.get("page", "?") for doc in docs})
                st.caption(f"📖 Sources: page {', '.join(str(p) for p in pages_used)}")

        st.session_state.messages.append({"role": "assistant", "content": answer})


if __name__ == "__main__":
    main()