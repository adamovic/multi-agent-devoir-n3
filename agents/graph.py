from typing import Literal
from langgraph.graph import StateGraph, START, END
from agents.state import AgentState
from agents.supervisor import supervisor_node
from agents.text_agent import text_retriever_node
from agents.visual_agent import visual_retriever_node
from agents.synthesis_agent import synthesis_node
from agents.validator_agent import validator_node
from core.logger import logger


def route_supervisor(state: AgentState) -> Literal["text_retriever", "visual_retriever", "synthesis"]:
    """Aiguille depuis le Superviseur selon l'intention détectée."""
    intent = state.get("intent", "hybrid_query")
    if intent == "visual_query":
        return "visual_retriever"
    elif intent == "general_query":
        return "synthesis"
    else:
        # text_query ou hybrid_query commencent par la recherche textuelle
        return "text_retriever"


def route_after_text(state: AgentState) -> Literal["visual_retriever", "synthesis"]:
    """Après la recherche textuelle, décide si une recherche d'image est requise."""
    intent = state.get("intent", "hybrid_query")
    if intent == "hybrid_query":
        return "visual_retriever"
    return "synthesis"


def route_validator(state: AgentState) -> Literal["synthesis", "__end__"]:
    """Évalue si la réponse est validée ou si une réitération est nécessaire."""
    status = state.get("validation_status", "passed")
    iteration = state.get("iteration_count", 1)

    if status == "passed" or iteration >= 2:
        return "__end__"

    logger.warning(f"[Graph] Boucle de correction déclenchée par le validateur (Itération {iteration})")
    return "synthesis"


def create_multimodal_rag_graph():
    """
    Compile et configure le graphe d'orchestration multi-agent LangGraph.
    """
    builder = StateGraph(AgentState)

    # 1. Ajout des nœuds agents
    builder.add_node("supervisor", supervisor_node)
    builder.add_node("text_retriever", text_retriever_node)
    builder.add_node("visual_retriever", visual_retriever_node)
    builder.add_node("synthesis", synthesis_node)
    builder.add_node("validator", validator_node)

    # 2. Ajout des arêtes de départ et de routage
    builder.add_edge(START, "supervisor")

    builder.add_conditional_edges(
        "supervisor",
        route_supervisor,
        {
            "text_retriever": "text_retriever",
            "visual_retriever": "visual_retriever",
            "synthesis": "synthesis"
        }
    )

    builder.add_conditional_edges(
        "text_retriever",
        route_after_text,
        {
            "visual_retriever": "visual_retriever",
            "synthesis": "synthesis"
        }
    )

    builder.add_edge("visual_retriever", "synthesis")
    builder.add_edge("synthesis", "validator")

    builder.add_conditional_edges(
        "validator",
        route_validator,
        {
            "synthesis": "synthesis",
            "__end__": END
        }
    )

    graph = builder.compile()
    logger.info("Graphe multi-agent LangGraph compilé avec succès.")
    return graph

