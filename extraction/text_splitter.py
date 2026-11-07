import re
from typing import List, Dict, Any
from core.config import settings
from core.logger import logger


class TextSplitter:
    """
    Découpe le texte en fragments courts et cohérents optimisés
    pour les limites du tokenizer CLIP (limite dure à 77 tokens).
    """

    def __init__(self, chunk_size_words: int = 50, overlap_words: int = 10):
        self.chunk_size = chunk_size_words or settings.CHUNK_SIZE
        self.overlap = overlap_words or settings.CHUNK_OVERLAP

    def split_page(self, page_data: Dict[str, Any], short_hash: str, pdf_name: str) -> List[Dict[str, Any]]:
        """
        Découpe le texte d'une page en morceaux (chunks).

        Args:
            page_data: Dict contenant 'page', 'text', 'char_count'
            short_hash: Hash court du document
            pdf_name: Nom du document source

        Returns:
            Liste de fragments avec leurs métadonnées
        """
        text = page_data.get("text", "")
        page_num = page_data.get("page", 1)

        if not text or not text.strip():
            return []

        # Nettoyage basique des retours à la ligne intempestifs
        cleaned_text = re.sub(r"\s+", " ", text).strip()
        words = cleaned_text.split()

        if not words:
            return []

        chunks: List[Dict[str, Any]] = []
        step = max(1, self.chunk_size - self.overlap)
        chunk_idx = 0

        for i in range(0, len(words), step):
            segment_words = words[i:i + self.chunk_size]
            chunk_content = " ".join(segment_words).strip()

            if len(chunk_content) < 15:  # ignorer les fragments quasi vides
                continue

            chunk_id = f"{short_hash}_p{page_num}_c{chunk_idx+1}"
            chunks.append({
                "id": chunk_id,
                "text": chunk_content,
                "page": page_num,
                "chunk_index": chunk_idx + 1,
                "pdf_name": pdf_name,
                "word_count": len(segment_words),
                "type": "texte"
            })
            chunk_idx += 1

            if i + self.chunk_size >= len(words):
                break

        return chunks

    def split_document(self, extracted_doc: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Découpe l'ensemble des pages d'un document extrait."""
        all_chunks: List[Dict[str, Any]] = []
        short_hash = extracted_doc["short_hash"]
        pdf_name = extracted_doc["pdf_name"]

        for page in extracted_doc.get("pages", []):
            page_chunks = self.split_page(page, short_hash, pdf_name)
            all_chunks.extend(page_chunks)

        logger.info(f"Découpage terminé : {len(all_chunks)} chunks créés pour {pdf_name}.")
        return all_chunks

