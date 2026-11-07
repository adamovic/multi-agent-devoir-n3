from typing import TypedDict, List, Dict, Any, Optional, Literal, Annotated
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    """
    État partagé et typé circulant entre les nœuds du graphe LangGraph.
    """
    messages: Annotated[List[BaseMessage], add_messages]
    query_text: str
    query_image_path: Optional[str]
    intent: Literal["text_query", "visual_query", "hybrid_query", "general_query"]
    search_query: str
    requires_vision_analysis: bool

    # Résultats de récupération
    text_contexts: List[Dict[str, Any]]
    image_contexts: List[Dict[str, Any]]
    visual_analyses: List[Dict[str, Any]]

    # Étape de rédaction & raisonnement
    draft_response: str

    # Étape de validation factuelle
    validation_status: Literal["passed", "insufficient_evidence", "hallucination_detected"]
    critique: str
    iteration_count: int

    # Sortie finale formatée
    final_response: str
    sources_cited: List[Dict[str, Any]]

    # Trace d'exécution pour le monitoring
    execution_trace: List[Dict[str, Any]]

