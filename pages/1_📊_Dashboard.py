import streamlit as st
import torch
from core.config import settings
from vectorstore.chroma_manager import ChromaManager
from ui.components import apply_custom_css, render_metric_card

st.set_page_config(page_title="Dashboard | RAG Multimodal", page_icon="📊", layout="wide")
apply_custom_css()

st.title("📊 Dashboard & Métriques du Système")
st.markdown("Vue synthétique de l'état de la base de données vectorielle et de l'environnement matériel.")

chroma = ChromaManager()
stats = chroma.get_stats()

col1, col2, col3, col4 = st.columns(4)

with col1:
    render_metric_card("Enregistrements Totaux", stats["total_records"])
with col2:
    render_metric_card("Fragments Textuels", stats["text_chunks"])
with col3:
    render_metric_card("Figures Extraites", stats["images"])
with col4:
    render_metric_card("Documents Uniques", len(stats["unique_documents"]))

st.markdown("---")

col_left, col_right = st.columns([1, 1])

with col_left:
    st.subheader("⚙️ Environnement & Modèles")
    device_name = "CUDA (GPU)" if torch.cuda.is_available() else "CPU"
    st.markdown(f"- **Périphérique d'inférence :** `{device_name}`")
    st.markdown(f"- **Modèle d'Embeddings :** `{settings.CLIP_MODEL_NAME}` (OpenCLIP)")
    st.markdown(f"- **Dimension des vecteurs :** `{settings.EMBEDDING_DIM}` (Espace latent partagé)")
    st.markdown(f"- **Métrique d'indexation :** `Distance Cosinus (HNSW)`")
    st.markdown(f"- **Collection ChromaDB :** `{settings.COLLECTION_NAME}`")
    st.markdown(f"- **LLM / VLM Configuré :** `{settings.DEFAULT_TEXT_MODEL}`")

with col_right:
    st.subheader("📚 Documents Indexés")
    if stats["unique_documents"]:
        for doc in stats["unique_documents"]:
            st.success(f"📄 **{doc}**")
    else:
        st.info("Aucun document n'est encore indexé. Rendez-vous sur la page **Documents** pour indexer votre premier PDF.")

st.markdown("---")
st.subheader("🧩 Architecture de l'Espace Multimodal")
st.markdown("""
```
                   ┌───────────────────────────────────┐
                   │ OpenCLIP ViT-B-32 (Espace Latent) │
                   └─────────────────┬─────────────────┘
                                     │ Projection 512-d
            ┌────────────────────────┴────────────────────────┐
            ▼                                                 ▼
   [ Text Chunks ]                                   [ Figures Extraites ]
  (40-60 mots / page)                                (Images PNG haute rés.)
            │                                                 │
            └────────────────────────┬────────────────────────┘
                                     ▼
                   ┌───────────────────────────────────┐
                   │    ChromaDB (Cosine Similarity)   │
                   └───────────────────────────────────┘
```
""")

