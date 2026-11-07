import json
import time
from typing import Dict, Any
from core.logger import logger
from llm.factory import LLMFactory
from llm.prompts import SUPERVISOR_SYSTEM_PROMPT
from agents.state import AgentState


def supervisor_node(state: AgentState) -> Dict[str, Any]:
    """
    Nœud Superviseur / Routeur :
    Analyse l'intention de la requête et oriente vers les agents spécialisés.
    """
    start_time = time.time()
    query = state.get("query_text", "").strip()
    image_path = state.get("query_image_path")
    trace = list(state.get("execution_trace", []))

    logger.info(f"[Supervisor] Analyse de la requête : '{query}' (Image fournie: {bool(image_path)})")

    # Si une image est fournie directement en entrée, c'est obligatoirement visual ou hybrid
    if image_path and not query:
        intent = "visual_query"
        search_query = "Transformer architecture diagrams and figures"
        requires_vision = True
        reasoning = "Requête par image uniquement : recherche visuelle prioritaire."
    else:
        # Analyse LLM de l'intention
        llm = LLMFactory.get_chat_model(temperature=0.0)
        user_prompt = f"Requête utilisateur : {query}\nImage jointe : {'Oui' if image_path else 'Non'}"

        try:
            response = llm.invoke([
                {"role": "system", "content": SUPERVISOR_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt}
            ])
            content = response.content
            # Extraction JSON robuste
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0].strip()
            elif "```" in content:
                content = content.split("```")[1].split("```")[0].strip()

            parsed = json.loads(content)
            intent = parsed.get("intent", "hybrid_query")
            search_query = parsed.get("search_query", query)
            requires_vision = parsed.get("requires_vision_analysis", (intent in ["visual_query", "hybrid_query"]))
            reasoning = parsed.get("reasoning", "Routage standard")

        except Exception as e:
            logger.warning(f"[Supervisor] Erreur de parsing LLM ({e}), repli heuristique.")
            lower_q = query.lower()
            if any(w in lower_q for w in ["figure", "image", "schéma", "diagramme", "architecture", "fig"]):
                intent = "visual_query" if "figure" in lower_q else "hybrid_query"
                requires_vision = True
            elif any(w in lower_q for w in ["bonjour", "salut", "qui es-tu", "merci"]):
                intent = "general_query"
                requires_vision = False
            else:
                intent = "text_query"
                requires_vision = False
            search_query = query
            reasoning = "Routage par mots-clés suite à l'indisponibilité du LLM."

    duration = round(time.time() - start_time, 3)
    trace.append({
        "node": "supervisor",
        "action": f"Routage vers '{intent}'",
        "details": {
            "intent": intent,
            "search_query": search_query,
            "requires_vision": requires_vision,
            "reasoning": reasoning
        },
        "duration_sec": duration
    })

    return {
        "intent": intent,
        "search_query": search_query,
        "requires_vision_analysis": requires_vision,
        "execution_trace": trace
    }

