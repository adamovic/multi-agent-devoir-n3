import streamlit as st
from core.config import settings
from ui.components import apply_custom_css

# Configuration globale de la page Streamlit
st.set_page_config(
    page_title="RAG Multimodal Multi-Agent",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

apply_custom_css()

# En-tête principal
st.markdown('<div class="main-header">🤖 Plateforme RAG Multimodal & Multi-Agent</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Système d\'analyse et d\'interrogation de documents scientifiques complexes avec LangGraph & OpenCLIP</div>', unsafe_allow_html=True)

st.markdown("""
Bienvenue sur la plateforme intelligente de **RAG Multimodal et Multi-Agent**.

Ce système a été conçu pour combiner :
- **Extraction Multimodale :** Découpage du texte et extraction des figures d'articles scientifiques (PyMuPDF).
- **Espace Latent Partagé :** Embeddings unifiés pour textes et images via **OpenCLIP ViT-B-32** (512 dimensions).
- **Indexation Vectorielle :** Stockage persistant et recherche cosinus avec **ChromaDB**.
- **Orchestration Multi-Agent :** Graphe décisionnel sous **LangGraph** composé de :
  - 🧭 **Superviseur :** Classification d'intention et routage adaptatif.
  - 📄 **Agent Textuel :** Recherche sémantique ciblée dans les chunks de texte.
  - 🖼️ **Agent Visuel & VLM :** Recherche de figures et interprétation de diagrammes par Vision-Language Model.
  - 🧠 **Agent de Synthèse :** Raisonnement ReAct et rédaction avec citations documentaires exactes.
  - 🛡️ **Agent de Validation :** Fact-checking anti-hallucination et audit de fidélité.

---
### 🧭 Navigation
Utilisez le menu latéral pour accéder aux différentes vues :
1. **📊 Dashboard :** Statistiques globales de la base vectorielle et santé du système.
2. **📁 Gestion Documentaire :** Téléchargement, extraction et indexation de nouveaux PDF.
3. **🔍 Recherche Directe :** Sandbox de recherche multimodale (texte ou image de requête).
4. **💬 Chat Multi-Agent :** Assistant conversationnel avec streaming des sources et vignettes des figures.
5. **🧠 Monitoring des Agents :** Visualisation interactive du flux d'exécution LangGraph et timeline des décisions.
6. **📈 Évaluation :** Batterie de tests automatisés et benchmarks de fidélité.
""")

# Barre latérale d'informations
with st.sidebar:
    st.image("https://upload.wikimedia.org/wikipedia/commons/1/10/PyTorch_logo_icon.svg", width=60)
    st.title("Système RAG Multi-Agent")
    st.caption("Module Multi-Agent & RAG Avancé")
    st.markdown("---")
    st.markdown("**Modèle Multimodal :** `OpenCLIP ViT-B-32`")
    st.markdown("**Base Vectorielle :** `ChromaDB (Cosine)`")
    st.markdown(f"**LLM par défaut :** `{settings.DEFAULT_TEXT_MODEL}`")
    st.markdown("---")
    st.info("💡 **Conseil :** Débutez par l'indexation de l'article *'Attention Is All You Need'* dans la page **Gestion Documentaire**.")

