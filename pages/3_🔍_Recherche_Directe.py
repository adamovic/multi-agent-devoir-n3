from pathlib import Path
import streamlit as st
from PIL import Image
from core.config import settings
from vectorstore.chroma_manager import ChromaManager
from embeddings.clip_encoder import CLIPEncoder
from ui.components import apply_custom_css, render_image_preview

st.set_page_config(page_title="Recherche Directe | RAG Multimodal", page_icon="🔍", layout="wide")
apply_custom_css()

st.title("🔍 Recherche Multimodale Directe (Sandbox)")
st.markdown("Testez directement la recherche sémantique par similarité cosinus dans ChromaDB à partir d'une requête textuelle ou visuelle.")

chroma = ChromaManager()
encoder = CLIPEncoder()

col_query_type, col_filter, col_k = st.columns([2, 1, 1])

with col_query_type:
    mode = st.radio("Type de requête en entrée :", ["Texte", "Image"], horizontal=True)

with col_filter:
    filter_choice = st.selectbox("Filtrer les cibles :", ["Tous", "Textes uniquement", "Images uniquement"])

with col_k:
    k_val = st.slider("Nombre de résultats (K) :", min_value=1, max_value=10, value=5)

type_filter = None
if filter_choice == "Textes uniquement":
    type_filter = "texte"
elif filter_choice == "Images uniquement":
    type_filter = "image"

query_vector = None
preview_query_img = None

if mode == "Texte":
    text_query = st.text_input(
        "Saisir votre recherche :",
        value="Transformer model architecture and multi-head attention",
        placeholder="Ex: Scaled dot-product attention formula..."
    )
    search_clicked = st.button("🔎 Rechercher", type="primary")

    if search_clicked and text_query:
        with st.spinner("Calcul du vecteur CLIP et recherche cosinus..."):
            query_vector = encoder.encode_text(text_query)

else:
    uploaded_query_img = st.file_uploader("Téléverser une image de requête :", type=["png", "jpg", "jpeg"])
    if uploaded_query_img:
        preview_query_img = Image.open(uploaded_query_img)
        st.image(preview_query_img, caption="Image de requête", width=300)
        search_clicked = st.button("🔎 Rechercher par Image", type="primary")

        if search_clicked:
            with st.spinner("Calcul du vecteur CLIP image et recherche..."):
                query_vector = encoder.encode_image(preview_query_img)

# Affichage des résultats
if query_vector is not None:
    results = chroma.search(
        query_embedding=query_vector,
        k=k_val,
        type_filter=type_filter
    )

    st.markdown("---")
    st.subheader(f"Top {len(results)} Résultats Trouvés")

    if not results:
        st.warning("Aucun résultat ne correspond à votre requête. Vérifiez que des documents sont bien indexés.")
    else:
        for idx, res in enumerate(results, start=1):
            meta = res.get("metadata", {})
            res_type = meta.get("type", "inconnu")
            sim = res.get("similarity", 0.0)
            page = meta.get("page", "?")
            pdf = meta.get("pdf_name", "Document")

            with st.container():
                st.markdown(f"#### Résultat #{idx} — Type: `{res_type.upper()}` | Page: `{page}` | Similarité Cosinus: **{sim:.4f}**")

                if res_type == "texte":
                    st.info(f"**Extrait :**\n\n{res.get('document', '')}")
                elif res_type == "image":
                    img_path = meta.get("source", "")
                    col_img, col_info = st.columns([1, 2])
                    with col_img:
                        render_image_preview(img_path, caption=meta.get("filename", ""))
                    with col_info:
                        st.markdown(f"- **Fichier :** `{meta.get('filename')}`")
                        st.markdown(f"- **Dimensions :** {meta.get('width', '?')} x {meta.get('height', '?')} px")
                        st.markdown(f"- **Source :** Page {page} de `{pdf}`")
                st.divider()

