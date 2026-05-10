import json
import os
from sentence_transformers import SentenceTransformer
import chromadb
from pathlib import Path
base_dir = Path(__file__).resolve().parent.parent

# STEP 1: Loading chunks 

CHUNKS_PATH = base_dir/"data"/"chunks"/"all_chunks.json"
def load_chunks(chunks_path: str = CHUNKS_PATH) -> list[dict]:
   
    with open(chunks_path, "r", encoding="utf-8") as f:
        chunks = json.load(f)
    print(f"Loaded {len(chunks)} chunks")
    return chunks


# STEP 2: Loading the embedding model


def load_model(model_name: str = "all-MiniLM-L6-v2") -> SentenceTransformer:

    print(f"Loading embedding model: {model_name}")
    model = SentenceTransformer(model_name)
    print("Model ready")
    return model


# STEP 3: Set up ChromaDB

PERSIST_DIR = base_dir/"data"/"vectorstore"
def setup_chromadb(persist_dir: Path = PERSIST_DIR) -> chromadb.Collection:

    persist_dir.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(path=str(persist_dir))
    collection = client.get_or_create_collection(
        name="mediguide",
        metadata={"hnsw:space": "cosine"}  # use cosine similarity for search
    )
    print(f"ChromaDB collection ready: {collection.name}")
    return collection


# STEP 4: Embedding and Storing


def embed_and_store(
    chunks: list[dict],
    model: SentenceTransformer,
    collection: chromadb.Collection,
    batch_size: int = 64
):
    # Check if already embedded — skip if collection already has data
    existing = collection.count()
    if existing > 0:
        print(f"Collection already has {existing} vectors. Skipping embedding.")
        print("Delete data/vectorstore/ folder to re-embed from scratch.")
        return

    print(f"Embedding {len(chunks)} chunks in batches of {batch_size}...")

    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]

        # Extract the parts ChromaDB needs
        ids        = [c["chunk_id"]    for c in batch]
        texts      = [c["text"]        for c in batch]
        metadatas  = [
            {
                "source_name": c["source_name"],
                "topic":       c["topic"],
                "url":         c["url"]
            }
            for c in batch
        ]

        # Convert texts → vectors (this is the actual embedding step)
        # model.encode() returns a numpy array of shape (batch_size, 384)
        embeddings = model.encode(texts, show_progress_bar=False)

        # .tolist() converts numpy array → plain Python list
        # ChromaDB requires plain Python lists, not numpy arrays
        collection.add(
            ids        = ids,
            embeddings = embeddings.tolist(),
            documents  = texts,
            metadatas  = metadatas
        )

        print(f"  Stored batch {i // batch_size + 1} "
              f"({min(i + batch_size, len(chunks))}/{len(chunks)} chunks)")

    print(f"\nDone. Total vectors in store: {collection.count()}")


# STEP 5: Testing retrieval to check whether its working


def test_retrieval(
    query: str,
    model: SentenceTransformer,
    collection: chromadb.Collection,
    top_k: int = 3
):
   
    print(f"\nQuery: '{query}'")
    print("-" * 50)

    query_vector = model.encode(query).tolist()

    results = collection.query(
        query_embeddings = [query_vector],
        n_results         = top_k,
        include           = ["documents", "metadatas", "distances"]
    )

    # results is a dict with lists-of-lists (ChromaDB supports batch queries)
    # [0] gets results for our single query
    for i, (doc, meta, dist) in enumerate(zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0]
    )):
        print(f"\nResult {i+1} | Source: {meta['source_name']} "
              f"| Topic: {meta['topic']} | Distance: {dist:.4f}")
        print(f"Text: {doc[:200]}...")  # show first 200 chars



# STEP 6: Main runner


def build_vectorstore():
    chunks     = load_chunks()
    model      = load_model()
    collection = setup_chromadb()

    embed_and_store(chunks, model, collection)

    # Test with a few queries so you can SEE it working
    test_queries = [
        "what temperature is considered a fever",
        "how to treat a headache at home",
        "signs of dehydration",
    ]
    for q in test_queries:
        test_retrieval(q, model, collection)


if __name__ == "__main__":
    build_vectorstore()