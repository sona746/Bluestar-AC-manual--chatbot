import os
import time

from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PDF_DIR = os.path.join(BASE_DIR, "pdfs")
if not os.path.isdir(PDF_DIR):
    PDF_DIR = BASE_DIR
FAISS_DIR = os.path.join(BASE_DIR, "faiss_db")


def build_index():
    start = time.time()
    docs = []

    for file in os.listdir(PDF_DIR):
        if file.lower().endswith(".pdf"):
            reader = PdfReader(os.path.join(PDF_DIR, file))
            for page_number, page in enumerate(reader.pages, start=1):
                docs.append(
                    Document(
                        page_content=page.extract_text() or "",
                        metadata={"source": file, "page": page_number},
                    )
                )

    print("Pages loaded:", len(docs))
    if not docs:
        raise SystemExit(f"No PDF files found in {PDF_DIR}")

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(docs)
    print("Chunks:", len(chunks))
    if not chunks:
        raise SystemExit("No text could be extracted from the PDF files.")

    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    batch_size = 50
    db = FAISS.from_documents(chunks[:batch_size], embeddings)
    print(f"Saved {min(batch_size, len(chunks))} / {len(chunks)} chunks")

    for i in range(batch_size, len(chunks), batch_size):
        db.add_documents(chunks[i : i + batch_size])
        print(f"Saved {min(i + batch_size, len(chunks))} / {len(chunks)} chunks")

    db.save_local(FAISS_DIR)
    print(f"Done in {time.time() - start:.0f} seconds")


def chat():
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    db = FAISS.load_local(
        FAISS_DIR,
        embeddings,
        allow_dangerous_deserialization=True,
    )
    retriever = db.as_retriever(search_kwargs={"k": 4})
    print("Chunks in database:", db.index.ntotal)

    llm = ChatOllama(model="llama3.2", temperature=0)
    prompt = ChatPromptTemplate.from_template(
        """
You are a helpful assistant for a Blue Star AC.
Use the context as the source for model-specific facts. Do not claim that general
advice comes from the manual. If the context does not answer a practical question,
briefly say that the manual does not specify it, then provide cautious, widely
accepted general guidance when safe and useful. For air-filter cleaning, advise the
user to switch off the AC, remove the filters according to the unit's instructions,
gently vacuum or rinse them with lukewarm water, let them dry completely in the
shade before reinstalling, and avoid reinstalling wet filters. Do not invent
model-specific steps; recommend checking the manual or contacting Blue Star if unsure.
Say "I don't know" only when neither the context nor safe general guidance can answer.

Context:
{context}

Question: {question}
"""
    )
    chain = prompt | llm | StrOutputParser()

    print("\nCollege chatbot ready! Type 'exit' to stop.\n")
    while True:
        question = input("You: ")
        if question.lower() in {"exit", "quit", "bye"}:
            print("Bot: Goodbye!")
            break

        docs = retriever.invoke(question)
        context = "\n\n".join(document.page_content for document in docs)
        answer = chain.invoke({"context": context, "question": question})
        print("Bot:", answer)
        sources = ", ".join(
            f"{document.metadata['source']} (page {document.metadata['page']})"
            for document in docs
        )
        print("Sources:", sources)
        print()


if __name__ == "__main__":
    build_index()
    chat()