from pathlib import Path
import streamlit as st
from PIL import Image
from core.config import settings
from agents.graph import create_multimodal_rag_graph
from ui.components import apply_custom_css, render_sources_accordion, render_image_preview

st.set_page_config(page_title="Chat Multi-Agent | RAG Multimodal", page_icon="💬", layout="wide")
apply_custom_css()

st.title("💬 Assistant Multi-Agent & RAG Multimodal")
st.markdown("Posez vos questions sur les documents PDF indexés. Les agents coopèrent pour rechercher, analyser les schémas et valider les réponses.")

# Initialisation du graphe LangGraph en session
if "rag_graph" not in st.session_state:
    with st.spinner("Initialisation de l'orchestrateur LangGraph..."):
        st.session_state.rag_graph = create_multimodal_rag_graph()

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "last_execution" not in st.session_state:
    st.session_state.last_execution = None

# Affichage de l'historique
for msg in st.session_state.chat_history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("image"):
            render_image_preview(msg["image"], caption="Image associée")
        if msg.get("sources"):
            render_sources_accordion(msg["sources"])

# Zone de saisie
st.markdown("---")
col_text, col_upload = st.columns([4, 1])

with col_upload:
    uploaded_img = st.file_uploader("🖼️ Joindre image", type=["png", "jpg", "jpeg"], label_visibility="collapsed")

with col_text:
    user_query = st.chat_input("Posez votre question (ex: 'Explique l'architecture Transformer et montre la figure 1')...")

if user_query:
    # Sauvegarde de l'image si uploadée
    temp_img_path = None
    if uploaded_img:
        temp_dir = settings.DATA_DIR / "temp"
        temp_dir.mkdir(parents=True, exist_ok=True)
        temp_img_path = temp_dir / uploaded_img.name
        with open(temp_img_path, "wb") as f:
            f.write(uploaded_img.getbuffer())

    # Ajout au chat utilisateur
    st.session_state.chat_history.append({
        "role": "user",
        "content": user_query,
        "image": str(temp_img_path) if temp_img_path else None
    })

    with st.chat_message("user"):
        st.markdown(user_query)
        if temp_img_path:
            render_image_preview(str(temp_img_path), caption="Image jointe")

    # Exécution du graphe multi-agent
    with st.chat_message("assistant"):
        with st.spinner("🧠 Concertation des agents (Superviseur -> Recherche -> VLM -> Synthèse -> Validation)..."):
            initial_state = {
                "messages": [],
                "query_text": user_query,
                "query_image_path": str(temp_img_path) if temp_img_path else None,
                "intent": "hybrid_query",
                "search_query": user_query,
                "requires_vision_analysis": True,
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

            final_state = st.session_state.rag_graph.invoke(initial_state)
            st.session_state.last_execution = final_state

            answer = final_state.get("final_response") or final_state.get("draft_response", "Aucune réponse générée.")
            sources = final_state.get("sources_cited", [])
            intent = final_state.get("intent", "hybrid_query")

            # Badges des agents activés
            pills_html = f"""
            <div style="margin-bottom: 0.5rem;">
                <span class="agent-pill pill-supervisor">🧭 Superviseur: {intent}</span>
                <span class="agent-pill pill-text">📄 Text Agent</span>
                <span class="agent-pill pill-visual">🖼️ Visual Agent & VLM</span>
                <span class="agent-pill pill-validator">🛡️ Validation: {final_state.get('validation_status')}</span>
            </div>
            """
            st.markdown(pills_html, unsafe_allow_html=True)
            st.markdown(answer)

            # Galerie des images justificatives
            image_sources = [s for s in sources if s.get("type") == "image"]
            if image_sources:
                st.markdown("##### 🖼️ Figures scientifiques associées à la réponse :")
                img_cols = st.columns(min(3, len(image_sources)))
                for i_idx, img_s in enumerate(image_sources):
                    with img_cols[i_idx % len(img_cols)]:
                        render_image_preview(
                            img_s["chemin"],
                            caption=f"{img_s.get('filename')} (Page {img_s.get('page')})"
                        )

            # Accordéon des sources textuelles
            render_sources_accordion(sources)

            st.session_state.chat_history.append({
                "role": "assistant",
                "content": answer,
                "sources": sources
            })

