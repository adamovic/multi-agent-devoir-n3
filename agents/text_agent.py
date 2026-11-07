import time
from typing import Dict, Any, List
from core.logger import logger
from embeddings.clip_encoder import CLIPEncoder
from vectorstore.chroma_manager import ChromaManager
from agents.state import AgentState


def text_retriever_node(state: AgentState) -> Dict[str, Any]:
    """
    Nœud Agent de Recherche Textuelle :
    Interroge les chunks textuels dans ChromaDB via OpenCLIP.
    """
    start_time = time.time()
    search_query = state.get("search_query") or state.get("query_text", "")
    trace = list(state.get("execution_trace", []))

    logger.info(f"[TextRetriever] Recherche textuelle pour : '{search_query}'")

    encoder = CLIPEncoder()
    chroma = ChromaManager()

    # Encodage de la requête textuelle
    query_emb = encoder.encode_text(search_query)

    # Récupération des k meilleurs fragments de texte (k=5)
    results = chroma.search(
        query_embedding=query_emb,
        k=5,
        type_filter="texte"
    )

    formatted_texts: List[Dict[str, Any]] = []
    for rank, res in enumerate(results, start=1):
        meta = res.get("metadata", {})
        formatted_texts.append({
            "ref_id": f"[T{rank}]",
            "id": res.get("id"),
            "content": res.get("document", ""),
            "page": meta.get("page", -1),
            "pdf_name": meta.get("pdf_name", "document.pdf"),
            "similarity": res.get("similarity", 0.0)
        })

    duration = round(time.time() - start_time, 3)
    trace.append({
        "node": "text_retriever",
        "action": f"{len(formatted_texts)} fragments textuels récupérés",
        "details": {
            "query": search_query,
            "top_similarity": formatted_texts[0]["similarity"] if formatted_texts else 0.0,
            "pages_found": [t["page"] for t in formatted_texts]
        },
        "duration_sec": duration
    })

    logger.info(f"[TextRetriever] {len(formatted_texts)} fragments trouvés en {duration}s.")
    return {
        "text_contexts": formatted_texts,
        "execution_trace": trace
    }

