from PyPDF2 import PdfReader
from app.embeddings import get_embedding_model
from app.qdrant_helper import get_qdrant

COLLECTION_NAME = "Neura-Dynamics"

def ingest_pdf_to_qdrant(pdf_path):
    qdrant = get_qdrant()
    st_model = get_embedding_model()
    with open(pdf_path, "rb") as f:
        reader = PdfReader(f)
        text = "".join(page.extract_text() for page in reader.pages)
    chunks = [text[i:i+500] for i in range(0, len(text), 500)]
    embeddings = st_model.encode(chunks)
    qdrant.recreate_collection(COLLECTION_NAME, vectors_config={"size":embeddings.shape[1], "distance":"Cosine"})
    for idx, (chunk, emb) in enumerate(zip(chunks, embeddings)):
        qdrant.upsert(COLLECTION_NAME, points=[{"id": idx, "vector": emb.tolist(), "payload": {"text": chunk}}])

def get_relevant_chunks(query, top_k=3):
    st_model = get_embedding_model()
    qdrant = get_qdrant()
    emb = st_model.encode([query])[0]
    results = qdrant.search(COLLECTION_NAME, query_vector=emb.tolist(), limit=top_k)
    return [hit.payload["text"] for hit in results]
