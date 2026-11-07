from pathlib import Path
from typing import Dict, Any, List
import streamlit as st
from PIL import Image


def apply_custom_css():
    """Applique des styles CSS modernes et épurés pour l'interface."""
    st.markdown("""
    <style>
        .main-header {
            font-size: 2.2rem;
            font-weight: 700;
            color: #1E3A8A;
            margin-bottom: 0.2rem;
        }
        .sub-header {
            font-size: 1.1rem;
            color: #4B5563;
            margin-bottom: 1.5rem;
        }
        .metric-card {
            background-color: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 1.2rem;
            text-align: center;
            box-shadow: 0 1px 3px rgba(0,0,0,0.05);
        }
        .metric-value {
            font-size: 2rem;
            font-weight: 700;
            color: #2563EB;
        }
        .metric-label {
            font-size: 0.9rem;
            color: #64748B;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }
        .source-box {
            background-color: #F1F5F9;
            border-left: 4px solid #3B82F6;
            padding: 0.8rem;
            border-radius: 4px;
            margin-bottom: 0.8rem;
            font-size: 0.9rem;
        }
        .agent-pill {
            display: inline-block;
            padding: 0.2rem 0.6rem;
            border-radius: 12px;
            font-size: 0.8rem;
            font-weight: 600;
            margin-right: 0.4rem;
        }
        .pill-supervisor { background-color: #E0E7FF; color: #3730A3; }
        .pill-text { background-color: #DCFCE7; color: #166534; }
        .pill-visual { background-color: #FEF3C7; color: #92400E; }
        .pill-synthesis { background-color: #F3E8FF; color: #6B21A8; }
        .pill-validator { background-color: #FCE7F3; color: #9D174D; }
    </style>
    """, unsafe_allow_html=True)


def render_metric_card(label: str, value: Any, delta: str = ""):
    """Affiche une carte métrique stylisée."""
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-value">{value}</div>
        <div class="metric-label">{label}</div>
    </div>
    """, unsafe_allow_html=True)


def render_image_preview(image_path: str, caption: str = "", max_width: int = 500):
    """Affiche une image avec gestion sécurisée des erreurs et redimensionnement."""
    path = Path(image_path)
    if path.exists():
        try:
            with Image.open(path) as img:
                st.image(img, caption=caption or path.name, use_container_width=True)
        except Exception as e:
            st.error(f"Impossible de charger l'image {path.name}: {e}")
    else:
        st.warning(f"Fichier image non trouvé : {image_path}")


def render_sources_accordion(sources: List[Dict[str, Any]]):
    """Affiche les sources documentaires de manière claire et rétractable."""
    if not sources:
        return

    with st.expander("📚 Sources & Justifications Documentaires Consultées", expanded=False):
        for idx, src in enumerate(sources, 1):
            src_type = src.get("type", "texte")
            page = src.get("page", "?")
            pdf = src.get("pdf", "Document")

            if src_type == "texte":
                st.markdown(f"**[{idx}] 📄 {pdf} (Page {page})** — *Score: {src.get('similarity', 'N/A')}*")
                st.markdown(f"> {src.get('extrait', '')}")
            elif src_type == "image":
                st.markdown(f"**[{idx}] 🖼️ {pdf} (Page {page}) — Figure: {src.get('filename', '')}**")
                if src.get("chemin"):
                    render_image_preview(src["chemin"], caption=f"Page {page} — {src.get('filename')}")
            st.divider()

