import os, time
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import FAISS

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
        raise SystemExit("No text could be extracted from the PDF files")

    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
    batch_size = 50
    db = FAISS.from_documents(chunks[:batch_size], embeddings)
    print(f"Indexed {min(batch_size, len(chunks))} / {len(chunks)} chunks")
    for i in range(batch_size, len(chunks), batch_size):
        db.add_documents(chunks[i : i + batch_size])
        print(f"Indexed {min(i + batch_size, len(chunks))} / {len(chunks)} chunks")
    db.save_local(FAISS_DIR)
    print(f"Done in {time.time() - start:.0f} seconds")

import logging
import json
import os
import time

from flask import Flask, Response, jsonify, render_template, request, stream_with_context
from langchain_chroma import Chroma
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama, OllamaEmbeddings

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FAISS_DIR = os.path.join(BASE_DIR, "faiss_db")
EMBEDDING_MODEL = os.environ.get("BLUESTAR_EMBEDDING_MODEL", "nomic-embed-text")
CHAT_MODEL = os.environ.get("BLUESTAR_CHAT_MODEL", "llama3.2")

app = Flask(__name__)
app.config["JSON_SORT_KEYS"] = False
logger = logging.getLogger(__name__)

if __name__ == "__main__":
    index_file = os.path.join(FAISS_DIR, "index.faiss")
    metadata_file = os.path.join(FAISS_DIR, "index.pkl")
    if not (os.path.isfile(index_file) and os.path.isfile(metadata_file)):
        build_index()

retriever = None
chain = None
startup_error = None

try:
    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
    database = FAISS.load_local(
        FAISS_DIR,
        embeddings,
        allow_dangerous_deserialization=True,
    )
    if database.index.ntotal == 0:
        raise RuntimeError("The FAISS index is empty; run chdb.py to index the manual.")

    retriever = database.as_retriever(search_kwargs={"k": 4})
    llm = ChatOllama(model=CHAT_MODEL, temperature=0, num_ctx=4096, num_predict=180)
    prompt = ChatPromptTemplate.from_template("""
You are the Blue Star AC Manual Assistant. Answer clearly and concisely, usually in 2 to 4
short sentences. Use the reference context for model-specific facts and do not invent
features, button names, error-code meanings, settings, or maintenance instructions. If the
manual does not cover a question, say so plainly. You may then offer brief, widely accepted
general guidance when safe and useful, clearly labeling it as general advice rather than
manual instructions. For filter cleaning, recommend switching the unit off, removing the
filter only as described by its instructions, gently vacuuming or rinsing with lukewarm
water if appropriate, and letting it dry completely in the shade before reinstalling; do
not invent model-specific removal steps. For electrical, refrigerant, or repair issues,
recommend a qualified technician or Blue Star service. Use conversation history only to
understand follow-up references, not as evidence. If the retrieved manual context does not
support a specific detail, say that it cannot be confirmed from the available manual.

Recent conversation (for resolving follow-up references only):
{history}

Reference context:
{context}

User question: {question}
""")
    chain = prompt | llm | StrOutputParser()
except Exception as error:
    startup_error = str(error)
    logger.exception("Blue Star assistant initialization failed")


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/health")
def health():
    ready = retriever is not None and chain is not None
    return jsonify({
        "ready": ready,
        "assistant": "Blue Star AC Manual Assistant",
        "manual": "2-ton-blue-star-d-series-split-ac.pdf",
        "message": "Manual connected" if ready else (
            "Build the manual index and make sure Ollama is available."
        ),
    }), (200 if ready else 503)


@app.post("/api/chat")
def chat():
    if retriever is None or chain is None:
        return jsonify({
            "error": "The assistant is not ready. Run chdb.py to build the manual index, and make sure Ollama is running."
        }), 503

    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Send a JSON object containing a message."}), 400

    message = payload.get("message")
    if not isinstance(message, str) or not message.strip():
        return jsonify({"error": "Please enter a question."}), 400
    if len(message) > 2000:
        return jsonify({"error": "Your question must be 2000 characters or fewer."}), 413

    raw_history = payload.get("history", [])
    if not isinstance(raw_history, list):
        return jsonify({"error": "Conversation history must be a list of messages."}), 400

    history = []
    for item in raw_history[-8:]:
        if not isinstance(item, dict):
            continue
        role = item.get("role")
        content = item.get("content")
        if role in {"user", "assistant"} and isinstance(content, str) and content.strip():
            history.append({"role": role, "content": content.strip()[:1200]})

    try:
        started = time.perf_counter()
        previous_user_messages = [item["content"] for item in history if item["role"] == "user"]
        is_follow_up = bool(previous_user_messages) and (
            len(message.split()) <= 8
            or message.strip().lower().startswith(("and ", "but ", "what about ", "how about "))
        )
        retrieval_query = (
            f"{previous_user_messages[-1]}\nFollow-up question: {message.strip()}"
            if is_follow_up
            else message.strip()
        )
        documents = retriever.invoke(retrieval_query)
        retrieval_seconds = time.perf_counter() - started
        context = "\n\n".join(document.page_content for document in documents)
        history_text = "\n".join(
            f"{item['role'].capitalize()}: {item['content']}" for item in history
        ) or "No earlier messages."
        sources = []
        seen_sources = set()
        for document in documents:
            source = document.metadata.get("source", "Insurance reference")
            page = document.metadata.get("page")
            key = (source, page)
            if key not in seen_sources:
                seen_sources.add(key)
                sources.append({"source": source, "page": page})

        def generate():
            try:
                for token in chain.stream({
                    "context": context,
                    "question": message.strip(),
                    "history": history_text,
                }):
                    if token:
                        yield f"data: {json.dumps({'token': token}, ensure_ascii=False)}\n\n"
                yield f"data: {json.dumps({'done': True, 'sources': sources})}\n\n"
                logger.info("Chat completed: retrieval=%.3fs", retrieval_seconds)
            except Exception:
                logger.exception("Insurance response generation failed")
                yield f"data: {json.dumps({'error': 'The response could not be completed. Check that Ollama is running and the chat model is available.'})}\n\n"

        return Response(
            stream_with_context(generate()),
            mimetype="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )
    except Exception:
        logger.exception("Insurance chat request failed")
        return jsonify({
            "error": "I could not get a response. Check that Ollama is running and the configured models are installed."
        }), 502


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", "5000")), debug=False)
