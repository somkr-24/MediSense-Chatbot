import json
import os
import re
import nltk
from nltk.tokenize import sent_tokenize


def split_into_sentences(text: str) -> list[str]:
    sentences = sent_tokenize(text)
    return [s.strip() for s in sentences if len(s.strip()) > 30]


def make_chunks(sentences: list[str],
                window: int = 5,
                overlap: int = 2) -> list[str]:

    chunks = []
    step = window - overlap  # how far to advance each time

    for i in range(0, len(sentences), step):
        chunk_sentences = sentences[i : i + window]
        chunk_text = " ".join(chunk_sentences)
        if len(chunk_text) > 100:  # skip trivially small chunks
            chunks.append(chunk_text)

    return chunks


def process_file(filepath: str) -> list[dict]:
    with open(filepath, "r", encoding="utf-8") as f:
        article = json.load(f)

    sentences = split_into_sentences(article["text"])
    chunks = make_chunks(sentences, window=5, overlap=2)

    # Attach metadata to EVERY chunk — critical for citations later
    chunk_objects = []
    for i, chunk in enumerate(chunks):
        chunk_objects.append({
            "chunk_id": f"{article['topic']}_{article['source_name']}_{i}",
            "topic": article["topic"],
            "source_name": article["source_name"],
            "url": article["url"],
            "text": chunk
        })

    return chunk_objects


def process_all():
    raw_dir: str = "../data/raw"
    out_dir: str = "data/chunks"
    os.makedirs(out_dir, exist_ok=True)
    all_chunks = []

    for filename in os.listdir(raw_dir):
        if not filename.endswith(".json"):
            continue
        filepath = os.path.join(raw_dir, filename)
        chunks = process_file(filepath)
        all_chunks.extend(chunks)
        print(f"{filename} → {len(chunks)} chunks")

    out_path = os.path.join(out_dir, "all_chunks.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, indent=2)

    print(f"\nTotal chunks saved: {len(all_chunks)} → {out_path}")
    