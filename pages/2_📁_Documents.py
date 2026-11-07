from pathlib import Path
import streamlit as st
import pymupdf
from core.config import settings
from vectorstore.chroma_manager import ChromaManager
from vectorstore.indexer import DocumentIndexer
from extraction.pdf_extractor import PDFExtractor
from ui.components import apply_custom_css, render_image_preview

st.set_page_config(page_title="Documents | RAG Multimodal", page_icon="📁", layout="wide")
apply_custom_css()

st.title("📁 Gestion & Indexation des Documents")
st.markdown("Importez vos articles scientifiques pour extraire le texte, isoler les figures et calculer les embeddings multimodaux.")

chroma = ChromaManager()
indexer = DocumentIndexer()

# Section 1 : Sélection ou Import
st.subheader("1. Sélectionner ou Importer un PDF")
uploaded_file = st.file_uploader("Déposer un fichier PDF", type=["pdf"])

target_pdf_path = None

if uploaded_file is not None:
    dest_path = settings.PDF_DIR / uploaded_file.name
    with open(dest_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    target_pdf_path = dest_path
    st.success(f"Fichier téléchargé : `{uploaded_file.name}`")
else:
    # Fichiers existants dans data/pdfs/
    existing_pdfs = list(settings.PDF_DIR.glob("*.pdf"))
    if existing_pdfs:
        selected_name = st.selectbox(
            "Ou choisir un document existant dans 'data/pdfs/' :",
            options=[p.name for p in existing_pdfs]
        )
        target_pdf_path = settings.PDF_DIR / selected_name

if target_pdf_path and target_pdf_path.exists():
    st.markdown("---")
    st.subheader("2. Métadonnées du Document")

    sha256 = PDFExtractor.compute_sha256(target_pdf_path)
    file_size_kb = round(target_pdf_path.stat().st_size / 1024, 2)

    doc = pymupdf.open(target_pdf_path)
    total_pages = len(doc)
    doc.close()

    is_indexed = chroma.is_document_indexed(sha256)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Nom du fichier", target_pdf_path.name)
    col2.metric("Nombre de pages", total_pages)
    col3.metric("Taille", f"{file_size_kb} KB")
    col4.metric("Statut ChromaDB", "✅ Déjà indexé" if is_indexed else "⏳ Non indexé")

    st.code(f"SHA-256 : {sha256}", language="text")

    st.markdown("---")
    st.subheader("3. Lancer l'Indexation Multimodale")

    col_btn1, col_btn2 = st.columns([1, 4])
    with col_btn1:
        force = st.checkbox("Forcer la réindexation", value=False)
        start_btn = st.button("🚀 Lancer l'indexation", type="primary")

    if start_btn:
        progress_bar = st.progress(0.0)
        status_text = st.empty()

        def update_progress(pct: float, msg: str):
            progress_bar.progress(pct)
            status_text.info(msg)

        try:
            with st.spinner("Indexation en cours..."):
                result = indexer.index_pdf(
                    pdf_path=target_pdf_path,
                    force_reindex=force,
                    progress_callback=update_progress
                )

            if result["status"] == "success":
                st.success(f"🎉 Indexation réussie ! {result['text_chunks_indexed']} fragments de texte et {result['images_indexed']} figures ont été ajoutés à ChromaDB.")
            elif result["status"] == "already_indexed":
                st.warning("Ce document est déjà indexé. Cochez 'Forcer la réindexation' pour recalculer les embeddings.")
        except Exception as e:
            st.error(f"Erreur durant l'indexation : {e}")

    # Galerie des images extraites pour ce document
    st.markdown("---")
    st.subheader("4. Figures Extraites du Document")
    short_hash = sha256[:12]
    doc_images = list(settings.IMAGE_DIR.glob(f"{short_hash}_*.png")) + list(settings.IMAGE_DIR.glob(f"{short_hash}_*.jpeg"))
    if doc_images:
        st.write(f"**{len(doc_images)} figure(s) identifiée(s) :**")
        cols = st.columns(min(3, len(doc_images)))
        for idx, img_p in enumerate(doc_images):
            with cols[idx % len(cols)]:
                render_image_preview(str(img_p), caption=img_p.name)
    else:
        st.info("Aucune figure extraite pour le moment. Lancez l'indexation pour extraire les figures.")

