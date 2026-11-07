import time
from pathlib import Path
from typing import Dict, Any, List
from core.logger import logger
from embeddings.clip_encoder import CLIPEncoder
from vectorstore.chroma_manager import ChromaManager
from llm.factory import LLMFactory
from llm.prompts import VISION_SYSTEM_PROMPT
from agents.state import AgentState


def visual_retriever_node(state: AgentState) -> Dict[str, Any]:
    """
    Nœud Agent Visuel & VLM :
    1. Recherche les figures/schémas pertinents dans ChromaDB via OpenCLIP.
    2. Analyse le contenu visuel réel des figures trouvées avec le VLM.
    """
    start_time = time.time()
    search_query = state.get("search_query") or state.get("query_text", "")
    query_image = state.get("query_image_path")
    requires_vision = state.get("requires_vision_analysis", True)
    trace = list(state.get("execution_trace", []))

    encoder = CLIPEncoder()
    chroma = ChromaManager()

    logger.info(f"[VisualRetriever] Recherche de figures (requête image: {bool(query_image)})")

    # Si l'utilisateur a fourni une image, on recherche par similarité d'image à image
    if query_image and Path(query_image).exists():
        query_emb = encoder.encode_image(query_image)
    else:
        query_emb = encoder.encode_text(search_query)

    # Récupération des k meilleures images (k=3)
    results = chroma.search(
        query_embedding=query_emb,
        k=3,
        type_filter="image"
    )

    formatted_images: List[Dict[str, Any]] = []
    visual_analyses: List[Dict[str, Any]] = []

    for rank, res in enumerate(results, start=1):
        meta = res.get("metadata", {})
        img_path = meta.get("source", "")
        img_ref = f"[IMG{rank}]"

        img_data = {
            "ref_id": img_ref,
            "id": res.get("id"),
            "path": img_path,
            "page": meta.get("page", -1),
            "pdf_name": meta.get("pdf_name", "document.pdf"),
            "similarity": res.get("similarity", 0.0),
            "filename": meta.get("filename", "")
        }
        formatted_images.append(img_data)

        # Analyse VLM de la figure si demandée et fichier existant
        if requires_vision and img_path and Path(img_path).exists() and rank <= 2:
            logger.info(f"[VisualRetriever] Analyse VLM de {Path(img_path).name} (Page {meta.get('page')})...")
            analysis_prompt = (
                f"Décris et explique précisément le contenu de ce schéma scientifique en lien avec : '{search_query}'. "
                f"Quels sont les blocs et opérations représentés ?"
            )
            analysis_text = LLMFactory.analyze_image_with_vlm(
                image_path=Path(img_path),
                prompt=analysis_prompt,
                system_instruction=VISION_SYSTEM_PROMPT
            )
            visual_analyses.append({
                "ref_id": img_ref,
                "path": img_path,
                "page": meta.get("page", -1),
                "analysis": analysis_text
            })

    duration = round(time.time() - start_time, 3)
    trace.append({
        "node": "visual_retriever",
        "action": f"{len(formatted_images)} figures trouvées, {len(visual_analyses)} analysées par VLM",
        "details": {
            "images_found": [img["filename"] for img in formatted_images],
            "vlm_analyses_count": len(visual_analyses)
        },
        "duration_sec": duration
    })

    logger.info(f"[VisualRetriever] Terminé en {duration}s.")
    return {
        "image_contexts": formatted_images,
        "visual_analyses": visual_analyses,
        "execution_trace": trace
    }

