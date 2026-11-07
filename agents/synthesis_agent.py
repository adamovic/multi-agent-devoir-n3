import time
from typing import Dict, Any, List
from core.logger import logger
from llm.factory import LLMFactory
from llm.prompts import SYNTHESIS_SYSTEM_PROMPT
from agents.state import AgentState


def synthesis_node(state: AgentState) -> Dict[str, Any]:
    """
    Nœud Agent de Synthèse et de Raisonnement :
    Fusionne les extraits textuels et les analyses visuelles pour rédiger
    une réponse étayée avec citations des sources.
    """
    start_time = time.time()
    query = state.get("query_text", "")
    intent = state.get("intent", "hybrid_query")
    text_contexts = state.get("text_contexts", [])
    image_contexts = state.get("image_contexts", [])
    visual_analyses = state.get("visual_analyses", [])
    critique = state.get("critique", "")
    trace = list(state.get("execution_trace", []))

    logger.info(f"[SynthesisAgent] Début de la synthèse pour intention='{intent}'")

    # Cas particulier : Requête générale hors-document
    if intent == "general_query":
        llm = LLMFactory.get_chat_model(temperature=0.7)
        resp = llm.invoke([
            {"role": "system", "content": "Tu es un assistant scientifique courtois. Réponds brièvement en français."},
            {"role": "user", "content": query}
        ])
        content = resp.content if isinstance(resp.content, str) else str(resp.content)
        duration = round(time.time() - start_time, 3)
        trace.append({
            "node": "synthesis",
            "action": "Réponse conversationnelle directe (requête générale)",
            "details": {},
            "duration_sec": duration
        })
        return {
            "draft_response": content,
            "execution_trace": trace
        }

    # Construction du dossier de preuves documentaires
    context_blocks: List[str] = []

    # 1. Extraits textuels
    if text_contexts:
        context_blocks.append("### SOURCES TEXTUELLES EXTRAITES DU DOCUMENT :")
        for t in text_contexts:
            context_blocks.append(
                f"Source {t['ref_id']} [Document: {t['pdf_name']}, Page: {t['page']}, Similarité: {t['similarity']}]:\n"
                f"\"{t['content']}\"\n"
            )

    # 2. Analyses visuelles des figures
    if visual_analyses:
        context_blocks.append("### ANALYSES VISUELLES DES FIGURES SCIENTIFIQUES (VLM) :")
        for va in visual_analyses:
            context_blocks.append(
                f"Figure {va['ref_id']} [Page: {va['page']}]:\n"
                f"Contenu visuel décodé : {va['analysis']}\n"
            )
    elif image_contexts:
        context_blocks.append("### FIGURES SCIENTIFIQUES IDENTIFIÉES :")
        for img in image_contexts:
            context_blocks.append(
                f"Figure {img['ref_id']} [Fichier: {img['filename']}, Page: {img['page']}, Similarité: {img['similarity']}]"
            )

    combined_context = "\n".join(context_blocks)

    # Message utilisateur
    user_content = f"Question de l'utilisateur :\n{query}\n\n{combined_context}"
    if critique:
        user_content += f"\n\nNOTE DE CORRECTION DU VALIDATEUR PRÉCÉDENT :\n{critique}\nCorrige ces points dans ta nouvelle synthèse."

    llm = LLMFactory.get_chat_model(temperature=0.0)
    try:
        response = llm.invoke([
            {"role": "system", "content": SYNTHESIS_SYSTEM_PROMPT},
            {"role": "user", "content": user_content}
        ])
        draft = response.content if isinstance(response.content, str) else str(response.content)
    except Exception as e:
        logger.error(f"[SynthesisAgent] Erreur de génération LLM: {e}")
        # Synthèse de secours à partir des extraits
        snippets = [t["content"] for t in text_contexts[:2]]
        draft = "D'après les documents consultés :\n\n" + "\n\n".join(snippets)

    duration = round(time.time() - start_time, 3)
    trace.append({
        "node": "synthesis",
        "action": "Rédaction de la synthèse documentaire",
        "details": {
            "text_sources_used": len(text_contexts),
            "figures_used": len(visual_analyses) or len(image_contexts)
        },
        "duration_sec": duration
    })

    return {
        "draft_response": draft,
        "execution_trace": trace
    }

