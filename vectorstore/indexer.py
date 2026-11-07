from pathlib import Path
from typing import Dict, Any, Callable, Optional
import numpy as np
from core.logger import logger
from extraction.pdf_extractor import PDFExtractor
from extraction.text_splitter import TextSplitter
from embeddings.clip_encoder import CLIPEncoder
from vectorstore.chroma_manager import ChromaManager


class DocumentIndexer:
    """
    Orchestre le pipeline d'indexation complet d'un document PDF :
    Extraction -> Découpage -> Encodage CLIP -> Stockage ChromaDB.
    """

    def __init__(
        self,
        extractor: Optional[PDFExtractor] = None,
        splitter: Optional[TextSplitter] = None,
        encoder: Optional[CLIPEncoder] = None,
        chroma: Optional[ChromaManager] = None
    ):
        self.extractor = extractor or PDFExtractor()
        self.splitter = splitter or TextSplitter()
        self.encoder = encoder or CLIPEncoder()
        self.chroma = chroma or ChromaManager()

    def index_pdf(
        self,
        pdf_path: Path,
        force_reindex: bool = False,
        progress_callback: Optional[Callable[[float, str], None]] = None
    ) -> Dict[str, Any]:
        """
        Indexe un document PDF dans la base vectorielle.

        Args:
            pdf_path: Chemin du fichier PDF
            force_reindex: Si True, supprime et réindexe même si déjà présent
            progress_callback: Fonction callback(pourcentage, message) pour l'UI

        Returns:
            Bilan d'indexation (statistiques, statut)
        """
        pdf_path = Path(pdf_path)
        if not pdf_path.exists():
            raise FileNotFoundError(f"Fichier introuvable: {pdf_path}")

        def notify(pct: float, msg: str):
            if progress_callback:
                progress_callback(pct, msg)
            logger.info(f"[{int(pct*100)}%] {msg}")

        # 1. Vérification SHA-256
        notify(0.05, "Vérification de l'empreinte SHA-256...")
        pdf_hash = self.extractor.compute_sha256(pdf_path)
        already_indexed = self.chroma.is_document_indexed(pdf_hash)

        if already_indexed and not force_reindex:
            notify(1.0, f"Document '{pdf_path.name}' déjà indexé dans ChromaDB.")
            return {
                "status": "already_indexed",
                "pdf_name": pdf_path.name,
                "pdf_hash": pdf_hash,
                "message": "Le document existe déjà dans la base vectorielle."
            }

        if already_indexed and force_reindex:
            notify(0.1, "Suppression de l'ancienne version...")
            self.chroma.delete_document(pdf_hash)

        # 2. Extraction du texte et des images
        notify(0.2, f"Extraction du texte et des figures de {pdf_path.name}...")
        extracted_data = self.extractor.extract(pdf_path)

        # 3. Découpage du texte
        notify(0.4, "Découpage du texte en fragments compatibles CLIP...")
        text_chunks = self.splitter.split_document(extracted_data)

        # 4. Encodage et indexation des textes
        text_count = len(text_chunks)
        if text_count > 0:
            notify(0.6, f"Calcul des embeddings CLIP pour {text_count} fragments de texte...")
            texts_to_encode = [c["text"] for c in text_chunks]
            text_embeddings = self.encoder.encode_text(texts_to_encode)

            ids = [c["id"] for c in text_chunks]
            metadatas = [
                {
                    "type": "texte",
                    "pdf_name": pdf_path.name,
                    "pdf_hash": pdf_hash,
                    "page": c["page"],
                    "chunk_index": c["chunk_index"],
                    "word_count": c["word_count"],
                    "source": f"Page {c['page']} (chunk {c['chunk_index']})"
                }
                for c in text_chunks
            ]

            self.chroma.add_records(
                ids=ids,
                embeddings=text_embeddings,
                documents=texts_to_encode,
                metadatas=metadatas
            )

        # 5. Encodage et indexation des images
        images = extracted_data.get("images", [])
        image_count = len(images)
        if image_count > 0:
            notify(0.8, f"Calcul des embeddings CLIP pour {image_count} figures...")
            img_paths = [img["path"] for img in images]
            image_embeddings = self.encoder.encode_image(img_paths)

            img_ids = [img["id"] for img in images]
            img_docs = [
                f"Figure extraite de {pdf_path.name}, page {img['page']}. Fichier: {img['filename']}"
                for img in images
            ]
            img_metas = [
                {
                    "type": "image",
                    "pdf_name": pdf_path.name,
                    "pdf_hash": pdf_hash,
                    "page": img["page"],
                    "source": img["path"],
                    "filename": img["filename"],
                    "width": img["width"],
                    "height": img["height"]
                }
                for img in images
            ]

            self.chroma.add_records(
                ids=img_ids,
                embeddings=image_embeddings,
                documents=img_docs,
                metadatas=img_metas
            )

        notify(1.0, f"Indexation réussie : {text_count} textes, {image_count} figures.")
        return {
            "status": "success",
            "pdf_name": pdf_path.name,
            "pdf_hash": pdf_hash,
            "text_chunks_indexed": text_count,
            "images_indexed": image_count,
            "total_pages": extracted_data["total_pages"]
        }

