"""
app.py
------
FastAPI backend for the Medical Health RAG Chatbot.

Flow for a chat request:

    profile + query
        -> embed the query
        -> retrieve top matching chunks from ChromaDB
        -> build a prompt (system rules + profile + context + question)
        -> send prompt to Gemini (gemini-2.5-flash)
        -> return the answer + the source pages it came from

Run it from the backend/ folder:

    uvicorn app:app --reload
"""

import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from dotenv import load_dotenv

import chromadb
from sentence_transformers import SentenceTransformer
from google import genai


# ----------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------
load_dotenv()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CHROMA_DIR = os.path.join(BASE_DIR, "chroma_db")
FRONTEND_DIR = os.path.join(BASE_DIR, "..", "frontend")

EMBED_MODEL_NAME = "BAAI/bge-small-en-v1.5"
COLLECTION_NAME = "medical_docs"
GEMINI_MODEL = "gemini-2.5-flash"
TOP_K = 5

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

SYSTEM_INSTRUCTION = """You are a Medical Health Assistant.

Rules you must always follow:
1. Answer using ONLY the retrieved medical context provided below. Do not use outside knowledge.
2. Never fabricate or guess medical information that is not present in the context.
3. If the answer is not present in the retrieved context, clearly say you do not know
   and recommend the user consult a qualified healthcare professional.
4. If the question describes symptoms that could indicate a medical emergency,
   clearly advise the user to seek emergency medical attention immediately.
5. Always remind the user that this information is not a replacement for
   professional medical advice, diagnosis, or treatment.
6. Take the user's health profile (age, gender, height, weight, allergies,
   medical history) into account when it is relevant to the question,
   especially for allergy or medical-history conflicts.
"""


# ----------------------------------------------------------------------
# STARTUP: load models / clients once
# ----------------------------------------------------------------------
app = FastAPI(title="Medical Health RAG Chatbot")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

print("Loading embedding model...")
embed_model = SentenceTransformer(EMBED_MODEL_NAME)

chroma_client = chromadb.PersistentClient(path=CHROMA_DIR)
try:
    collection = chroma_client.get_collection(COLLECTION_NAME)
except Exception:
    collection = None
    print("WARNING: ChromaDB collection not found. Run build_db.py first.")

gemini_client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None


# ----------------------------------------------------------------------
# REQUEST / RESPONSE MODELS
# ----------------------------------------------------------------------
class HealthProfile(BaseModel):
    age: str = ""
    gender: str = ""
    height: str = ""
    weight: str = ""
    allergies: str = ""
    history: str = ""


class ChatRequest(BaseModel):
    profile: HealthProfile
    query: str


# ----------------------------------------------------------------------
# HELPERS
# ----------------------------------------------------------------------
def retrieve_chunks(query: str, top_k: int = TOP_K):
    """Embed the query and pull the closest chunks + metadata from ChromaDB."""
    query_embedding = embed_model.encode([query], normalize_embeddings=True).tolist()

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=top_k,
    )

    chunks = results["documents"][0]
    metadatas = results["metadatas"][0]
    return chunks, metadatas


def build_prompt(profile: HealthProfile, context: str, query: str) -> str:
    profile_text = (
        f"Age: {profile.age}\n"
        f"Gender: {profile.gender}\n"
        f"Height: {profile.height}\n"
        f"Weight: {profile.weight}\n"
        f"Allergies: {profile.allergies}\n"
        f"Past Medical History: {profile.history}"
    )

    return f"""{SYSTEM_INSTRUCTION}

USER HEALTH PROFILE:
{profile_text}

RETRIEVED MEDICAL CONTEXT:
{context}

USER QUESTION:
{query}

Answer the user's question following the rules above."""


# ----------------------------------------------------------------------
# ENDPOINTS
# ----------------------------------------------------------------------
@app.get("/api/library")
def get_library():
    """Returns the list of indexed documents and total chunk count."""
    if collection is None:
        return {"documents": [], "chunks": 0}

    all_items = collection.get()
    sources = sorted({meta["source"] for meta in all_items["metadatas"]})

    return {"documents": sources, "chunks": len(all_items["ids"])}


@app.post("/api/chat")
def chat(request: ChatRequest):
    if collection is None:
        return {
            "answer": "The medical knowledge base hasn't been built yet. "
                      "Please run build_db.py on the backend first.",
            "sources": [],
        }

    if gemini_client is None:
        return {
            "answer": "GEMINI_API_KEY is not set. Add it to backend/.env and restart the server.",
            "sources": [],
        }

    chunks, metadatas = retrieve_chunks(request.query)

    context = "\n\n---\n\n".join(chunks)
    prompt = build_prompt(request.profile, context, request.query)

    response = gemini_client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
    )

    # de-duplicate sources while keeping order
    seen = set()
    sources = []
    for meta in metadatas:
        key = (meta["source"], meta["page"])
        if key not in seen:
            seen.add(key)
            sources.append({"name": meta["source"], "page": meta["page"]})

    return {"answer": response.text, "sources": sources}


# ----------------------------------------------------------------------
# SERVE FRONTEND (must be added last so /api routes take priority)
# ----------------------------------------------------------------------
app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
