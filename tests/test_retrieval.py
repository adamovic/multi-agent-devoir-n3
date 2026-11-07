import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vectorstore.chroma_manager import ChromaManager
from embeddings.clip_encoder import CLIPEncoder

def test_retrieval():
    chroma = ChromaManager()
    encoder = CLIPEncoder()

    query = "Multi-head attention mechanism"
    q_vec = encoder.encode_text(query)

    results = chroma.search(query_embedding=q_vec, k=3, type_filter="texte")
    assert len(results) > 0
    assert "document" in results[0]
    assert "similarity" in results[0]
    assert results[0]["similarity"] > 0.0

    print(f"Top 1 résultat: Page {results[0]['page']} (Score: {results[0]['similarity']})")
    print("test_retrieval: PASSED")

if __name__ == "__main__":
    test_retrieval()
