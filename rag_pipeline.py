"""Academic practice project: RAG pipeline starter.
Chunking + keyword retrieval demo; full version uses embeddings + FAISS + LLM.
"""

def chunk_text(text, chunk_size=300, overlap=50):
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start:start + chunk_size])
        start += chunk_size - overlap
    return chunks

def retrieve(question, chunks, top_k=2):
    words = set(question.lower().split())
    scored = [(len(words & set(c.lower().split())), c) for c in chunks]
    scored.sort(reverse=True, key=lambda x: x[0])
    return [c for score, c in scored[:top_k] if score > 0]

if __name__ == "__main__":
    document = (
        "FinShield detects fraud using XGBoost and Isolation Forest. "
        "SHAP explains each alert. FastAPI serves predictions and PostgreSQL stores transactions. "
        "The React dashboard helps analysts review suspicious activity."
    )
    chunks = chunk_text(document, chunk_size=120, overlap=20)
    print("Chunks:", len(chunks))
    print("Retrieved:", retrieve("How does FinShield explain fraud alerts?", chunks))
    # Next: embed chunks, store in FAISS, retrieve by cosine similarity,
    # then prompt an LLM with retrieved context and cite sources.
