import os
import time
import chromadb
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq
from huggingface_hub import login
from sentence_transformers import SentenceTransformer

# ─────────────────────────────────────────────
# PATH SETUP
# ─────────────────────────────────────────────

BASE_DIR    = Path(__file__).resolve().parent.parent
PERSIST_DIR = BASE_DIR / "data" / "vectorstore"

load_dotenv(dotenv_path=BASE_DIR / ".env")

# Silence HF warning
login(token=os.getenv("HF_TOKEN"), add_to_git_credential=False)


# ─────────────────────────────────────────────
# STEP 1: Set up Groq client
# ─────────────────────────────────────────────

def load_groq_client() -> Groq:
    """
    Groq is a hardware company that runs open-source LLMs
    (like Llama) on their custom LPU chips (Language Processing Units).

    Why Groq over Gemini for this project:
      - No daily quota issues — 14,400 requests/day free
      - Faster responses than Gemini free tier
      - Llama 3.3 70B is a very capable open-source model
      - No credit card ever needed
      - Used in real production systems — good for resume

    The Groq client works exactly like OpenAI's client —
    same .chat.completions.create() pattern. This is intentional;
    Groq is OpenAI-API-compatible. Good to know for interviews.
    """
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError(
            f"GROQ_API_KEY not found. "
            f"Check your .env file at: {BASE_DIR / '.env'}"
        )
    client = Groq(api_key=api_key)
    print("Groq client ready — using Llama 3.3 70B")
    return client


# ─────────────────────────────────────────────
# STEP 2: Load embedding model + ChromaDB
# ─────────────────────────────────────────────

def load_resources():
    """
    Loads Phase 2 outputs — embedding model and vector store.

    The embedding model MUST be identical to what embedder.py used.
    Using a different model here = vectors are in a completely
    different space = retrieval returns wrong chunks.
    Think of it like GPS coordinates in two different map systems —
    the numbers mean different things.
    """
    print(f"Loading ChromaDB from: {PERSIST_DIR}")

    if not PERSIST_DIR.exists():
        raise FileNotFoundError(
            f"Vector store not found at {PERSIST_DIR}. "
            f"Run embedder.py first."
        )

    print("Loading embedding model...")
    embed_model = SentenceTransformer("all-MiniLM-L6-v2")

    chroma_client = chromadb.PersistentClient(path=str(PERSIST_DIR))
    collection    = chroma_client.get_collection("mediguide")
    print(f"Loaded {collection.count()} vectors")

    return embed_model, collection


# ─────────────────────────────────────────────
# STEP 3: Retrieve relevant chunks
# ─────────────────────────────────────────────

def retrieve_chunks(
    query: str,
    embed_model: SentenceTransformer,
    collection: chromadb.Collection,
    top_k: int = 4
) -> list[dict]:
    """
    Embeds the user query and finds the top_k most
    semantically similar chunks in ChromaDB.

    Why semantic search beats keyword search:
      Query:  "high temperature in adults"
      Keyword search finds: chunks containing those exact words
      Semantic search finds: chunks about fever, even if they
      never use the words "high temperature" — because the
      meaning is close in vector space.

    RELEVANCE_THRESHOLD = 0.5:
      Chunks with distance > 0.5 are likely off-topic.
      Filtering them prevents the LLM from getting confused
      by irrelevant context — called 'context pollution'.
    """
    RELEVANCE_THRESHOLD = 0.5

    query_vector = embed_model.encode(query).tolist()

    results = collection.query(
        query_embeddings=[query_vector],
        n_results=top_k,
        include=["documents", "metadatas", "distances"]
    )

    retrieved = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0]
    ):
        if dist < RELEVANCE_THRESHOLD:
            retrieved.append({
                "text":        doc,
                "source_name": meta["source_name"],
                "topic":       meta["topic"],
                "url":         meta["url"],
                "distance":    round(dist, 4)
            })

    return retrieved


# ─────────────────────────────────────────────
# STEP 4: Build the prompt
# ─────────────────────────────────────────────

def build_prompt(
    query: str,
    retrieved_chunks: list[dict],
    chat_history: list[dict]
) -> str:
    """
    Assembles everything the LLM needs into one prompt.

    Groq/Llama uses the OpenAI messages format — a list of
    role/content pairs. We build the full context as a single
    system message + user message rather than a raw string.
    This is handled in ask_groq() below.

    This function just builds the context string that goes
    inside those messages.
    """
    system = """You are MediSense, a responsible health information assistant.
You must follow these rules strictly:
  1. Answer ONLY using the provided context. Never use outside knowledge.
  2. Always mention which source (NHS, Healthline, Mayo Clinic) the info comes from.
  3. If the context lacks enough info, respond:
     "I don't have reliable information on that. Please consult a doctor."
  4. Always end every response with:
     "⚠️ This is for informational purposes only. Please consult a qualified doctor."
  5. Be concise — 3 to 5 sentences unless more detail is clearly needed.
  6. Never diagnose. Never recommend specific medications. Only inform."""

    # Context block
    if not retrieved_chunks:
        context_text = "No relevant information found in the knowledge base."
    else:
        context_parts = []
        for i, chunk in enumerate(retrieved_chunks):
            context_parts.append(
                f"[Source {i+1}: {chunk['source_name']} — {chunk['topic']}]\n"
                f"{chunk['text']}"
            )
        context_text = "\n\n".join(context_parts)

    return system, context_text


# ─────────────────────────────────────────────
# STEP 5: Call Groq — Llama 3.3 70B
# ─────────────────────────────────────────────

def ask_groq(
    query: str,
    system: str,
    context_text: str,
    chat_history: list[dict],
    client: Groq
) -> str:
    """
    Groq uses the OpenAI messages format — a list of dicts
    with 'role' and 'content' keys. Roles are:
      'system'    → instructions and rules for the model
      'user'      → what the human said
      'assistant' → what the model previously replied

    Why this format is better than a raw prompt string:
      The model was trained to distinguish these roles clearly.
      Passing history as actual role-tagged messages gives
      much better multi-turn performance than stuffing
      everything into one long string.

    Message structure we send:
      [system: rules + context]
      [user: turn 1]
      [assistant: turn 1 reply]
      [user: turn 2]
      [assistant: turn 2 reply]
      ... (last 4 turns)
      [user: current question]

    model = 'llama-3.3-70b-versatile':
      70 billion parameter model. Very capable at following
      complex instructions like our citation + disclaimer rules.
      'versatile' means it handles both short and long outputs well.

    temperature = 0.3:
      Low = factual and consistent. Right for health info.

    max_tokens = 512:
      Caps response at ~380 words. Enough for health answers.
    """

    # Build messages list
    messages = [
        {
            "role": "system",
            "content": (
                f"{system}\n\n"
                f"--- Knowledge Base Context ---\n"
                f"{context_text}\n"
                f"--- End of Context ---"
            )
        }
    ]

    # Add last 4 turns of history as proper role-tagged messages
    # This is cleaner than stuffing history into a string
    for turn in chat_history[-4:]:
        messages.append({
            "role":    turn["role"],      # "user" or "assistant"
            "content": turn["content"]
        })

    # Add current question
    messages.append({
        "role":    "user",
        "content": query
    })

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=messages,
        temperature=0.3,
        max_tokens=512,
    )

    return response.choices[0].message.content


# ─────────────────────────────────────────────
# STEP 6: Build citations
# ─────────────────────────────────────────────

def build_citations(retrieved_chunks: list[dict]) -> str:
    """
    Deduplicates by URL and builds a clean source list.
    Multiple chunks from the same article appear as one citation.
    """
    if not retrieved_chunks:
        return ""

    seen_urls      = set()
    unique_sources = []
    for chunk in retrieved_chunks:
        if chunk["url"] not in seen_urls:
            seen_urls.add(chunk["url"])
            unique_sources.append(chunk)

    lines = ["\n\n📚 Sources:"]
    for i, src in enumerate(unique_sources):
        lines.append(
            f"  [{i+1}] {src['source_name']} — "
            f"{src['topic']} ({src['url']})"
        )
    return "\n".join(lines)


# ─────────────────────────────────────────────
# STEP 7: Full RAG pipeline
# ─────────────────────────────────────────────

def answer_query(
    query: str,
    embed_model: SentenceTransformer,
    collection: chromadb.Collection,
    groq_client: Groq,
    chat_history: list[dict]
) -> tuple[str, list[dict]]:
    """
    Full pipeline:
      retrieve → build prompt → call Groq → citations → update history

    chat_history is owned by the caller (terminal loop or Streamlit).
    This function reads it, uses it, and returns the updated version.
    It never stores state itself — fully stateless.
    """
    retrieved            = retrieve_chunks(query, embed_model, collection)
    system, context_text = build_prompt(query, retrieved, chat_history)
    llm_answer           = ask_groq(query, system, context_text,
                                    chat_history, groq_client)
    citations            = build_citations(retrieved)
    full_answer          = llm_answer + citations

    # Store without citations — keeps LLM context clean
    chat_history.append({"role": "user",      "content": query})
    chat_history.append({"role": "assistant", "content": llm_answer})

    return full_answer, chat_history


# ─────────────────────────────────────────────
# STEP 8: Terminal chat loop
# ─────────────────────────────────────────────

def run_terminal_chat():
    """
    Test the full pipeline before building the Streamlit UI.

    Suggested queries to verify everything works:
      "diet in pregnancy"
      "what foods should I avoid"       ← tests chat memory
      "what is a fever"
      "how to treat food poisoning"
      "can I take ibuprofen for fever"  ← should add disclaimer
      "what is the stock market"        ← should say no info found
    """
    groq_client             = load_groq_client()
    embed_model, collection = load_resources()

    print("\n" + "="*50)
    print("  MediSense — Health Information Assistant")
    print("  Powered by Llama 3.3 70B via Groq + ChromaDB")
    print("  Type 'quit' to exit")
    print("="*50 + "\n")

    chat_history = []

    while True:
        query = input("You: ").strip()
        if not query:
            continue
        if query.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break

        print("\nMediSense: thinking...\n")

        answer, chat_history = answer_query(
            query, embed_model, collection, groq_client, chat_history
        )

        print(f"MediSense:\n{answer}")
        print("\n" + "-"*50 + "\n")


if __name__ == "__main__":
    run_terminal_chat()