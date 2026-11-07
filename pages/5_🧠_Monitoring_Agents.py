import streamlit as st
from ui.components import apply_custom_css

st.set_page_config(page_title="Monitoring Agents | RAG Multimodal", page_icon="🧠", layout="wide")
apply_custom_css()

st.title("🧠 Monitoring & Traçabilité Multi-Agent")
st.markdown("Visualisez le flux d'exécution LangGraph, la séquence des décisions d'agents et le temps d'inférence de chaque étape.")

# Schéma statique Mermaid du graphe
st.subheader("1. Architecture du Workflow LangGraph")
st.markdown("""
```mermaid
graph TD
    START([START: Requête Utilisateur]) --> Supervisor[🧭 Superviseur / Routeur]
    
    Supervisor -->|Intention: text_query| TextAgent[📄 Text Retriever Agent]
    Supervisor -->|Intention: visual_query| VisualAgent[🖼️ Visual & VLM Agent]
    Supervisor -->|Intention: hybrid_query| TextAgent
    Supervisor -->|Intention: general_query| Synthesis[🧠 Agent de Synthèse]
    
    TextAgent -->|Si hybrid_query| VisualAgent
    TextAgent -->|Sinon| Synthesis
    VisualAgent --> Synthesis
    
    Synthesis --> Validator[🛡️ Agent de Validation & Fact-Checking]
    
    Validator -->|passed ou itération >= 2| END([END: Réponse Finale & Sources])
    Validator -->|hallucination ou preuve insuffisante| Synthesis
    
    classDef nodeStyle fill:#EFF6FF,stroke:#3B82F6,stroke-width:2px;
    class Supervisor,TextAgent,VisualAgent,Synthesis,Validator nodeStyle;
```
""")

st.markdown("---")
st.subheader("2. Journal d'Exécution de la Dernière Requête")

last_exec = st.session_state.get("last_execution")

if not last_exec or not last_exec.get("execution_trace"):
    st.info("Aucune trace d'exécution enregistrée. Posez d'abord une question dans la page **Chat Multi-Agent** pour observer le monitoring en direct.")
else:
    traces = last_exec.get("execution_trace", [])
    total_time = sum(t.get("duration_sec", 0.0) for t in traces)

    col_meta1, col_meta2, col_meta3 = st.columns(3)
    col_meta1.metric("Intention Détectée", last_exec.get("intent", "Inconnue").upper())
    col_meta2.metric("Statut de Validation", last_exec.get("validation_status", "passed").upper())
    col_meta3.metric("Temps Total d'Exécution", f"{total_time:.3f} s")

    st.markdown("#### Timeline Détaillée des Décisions par Agent :")

    for step_idx, step in enumerate(traces, 1):
        node_name = step.get("node", "agent").upper()
        action = step.get("action", "")
        duration = step.get("duration_sec", 0.0)
        details = step.get("details", {})

        with st.expander(f"Étape {step_idx} : 🤖 Agent [{node_name}] — {action} ({duration:.3f}s)", expanded=True):
            st.json(details)

    st.markdown("---")
    st.subheader("3. État Global Partagé (`AgentState`)")
    with st.expander("Consulter le dictionnaire brut `AgentState`", expanded=False):
        # Filtrer pour ne pas afficher de trop gros objets binaires
        clean_state = {
            k: v for k, v in last_exec.items()
            if k not in ["messages"]
        }
        st.json(clean_state)

