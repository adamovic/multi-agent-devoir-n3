import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.graph import create_multimodal_rag_graph

def test_graph_execution():
    graph = create_multimodal_rag_graph()
    assert graph is not None

    initial_state = {
        "messages": [],
        "query_text": "What is the Transformer architecture and how does Self-Attention work?",
        "query_image_path": None,
        "intent": "hybrid_query",
        "search_query": "Transformer architecture and self-attention",
        "requires_vision_analysis": False,
        "text_contexts": [],
        "image_contexts": [],
        "visual_analyses": [],
        "draft_response": "",
        "validation_status": "passed",
        "critique": "",
        "iteration_count": 0,
        "final_response": "",
        "sources_cited": [],
        "execution_trace": []
    }

    output = graph.invoke(initial_state)

    assert "final_response" in output
    assert len(output["execution_trace"]) >= 3
    print("Graph execution successful!")
    print(f"Intention détectée: {output.get('intent')}")
    print(f"Sources citées: {len(output.get('sources_cited', []))}")
    print("test_graph_execution: PASSED")

if __name__ == "__main__":
    test_graph_execution()
