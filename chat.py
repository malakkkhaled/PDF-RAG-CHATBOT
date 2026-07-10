import os
import sys
from dotenv import load_dotenv

from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS

load_dotenv()

VECTORSTORE_DIR = "vectorstore"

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


def load_retriever_and_llm(vectorstore_name: str):
    embeddings = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)
    vectorstore = FAISS.load_local(
        os.path.join(VECTORSTORE_DIR, vectorstore_name),
        embeddings,
        allow_dangerous_deserialization=True,
    )
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
    llm = ChatGoogleGenerativeAI(model=CHAT_MODEL, temperature=0.2)
    return retriever, llm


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
    if len(sys.argv) < 2:
        print("Usage: python chat.py <vectorstore_name_without_pdf>")
        sys.exit(1)

    vectorstore_name = sys.argv[1]
    path = os.path.join(VECTORSTORE_DIR, vectorstore_name)
    if not os.path.exists(path):
        print(f"Vector store not found: {path}")
        print("Run ingest.py first to create one.")
        sys.exit(1)

    print("Loading the retriever and model... (a moment)")
    retriever, llm = load_retriever_and_llm(vectorstore_name)
    print("Ready! Type your question (or 'exit' to quit)\n")

    while True:
        question = input("Your question: ").strip()
        if question.lower() in ("exit", "quit"):
            break
        if not question:
            continue

        answer, docs = answer_question(question, retriever, llm)
        print(f"\nAnswer: {answer}\n")

        print("Sources (pages the answer was drawn from):")
        for doc in docs:
            page = doc.metadata.get("page", "?")
            print(f"  - page {page}")
        print()


if __name__ == "__main__":
    main()