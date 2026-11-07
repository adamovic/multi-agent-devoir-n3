import io
import hashlib
from pathlib import Path
from typing import List, Dict, Any, Optional
from PIL import Image
import pymupdf
from core.config import settings
from core.logger import logger


class PDFExtractor:
    """Extrait le texte et les figures d'un document PDF avec PyMuPDF."""

    def __init__(self, output_image_dir: Optional[Path] = None):
        self.output_image_dir = output_image_dir or settings.IMAGE_DIR
        self.output_image_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def compute_sha256(pdf_path: Path) -> str:
        """Calcule l'empreinte SHA-256 d'un fichier PDF."""
        sha256 = hashlib.sha256()
        with open(pdf_path, "rb") as f:
            while chunk := f.read(8192):
                sha256.update(chunk)
        return sha256.hexdigest()

    def extract(self, pdf_path: Path, min_image_size: int = 60) -> Dict[str, Any]:
        """
        Extrait le texte intégral et les images du document.

        Args:
            pdf_path: Chemin vers le fichier PDF
            min_image_size: Largeur et hauteur minimales en pixels pour ignorer les petites icônes

        Returns:
            Dictionnaire structuré contenant métadonnées, pages de texte et images extraites.
        """
        pdf_path = Path(pdf_path)
        if not pdf_path.exists():
            raise FileNotFoundError(f"Fichier introuvable: {pdf_path}")

        pdf_hash = self.compute_sha256(pdf_path)
        short_hash = pdf_hash[:12]
        doc = pymupdf.open(pdf_path)

        num_pages = len(doc)
        logger.info(f"Début de l'extraction de '{pdf_path.name}' ({num_pages} pages, SHA256: {short_hash})")

        pages_text: List[Dict[str, Any]] = []
        extracted_images: List[Dict[str, Any]] = []
        total_images_found = 0

        for page_idx in range(num_pages):
            page_num = page_idx + 1
            page = doc[page_idx]

            # 1. Extraction du texte
            text = page.get_text("text").strip()
            pages_text.append({
                "page": page_num,
                "text": text,
                "char_count": len(text)
            })

            # 2. Extraction des images
            image_list = page.get_images(full=True)
            for img_idx, img_info in enumerate(image_list):
                xref = img_info[0]
                try:
                    base_image = doc.extract_image(xref)
                    image_bytes = base_image["image"]
                    image_ext = base_image["ext"]

                    # Validation PIL & dimensions
                    with Image.open(io.BytesIO(image_bytes)) as pil_img:
                        width, height = pil_img.size
                        if width < min_image_size or height < min_image_size:
                            # Ignorer les puces, filets ou séparateurs décoratifs
                            continue

                        # Nom unique et reproductible
                        img_filename = f"{short_hash}_page_{page_num}_img_{img_idx+1}.{image_ext}"
                        img_path = self.output_image_dir / img_filename

                        # Sauvegarde
                        pil_img.save(img_path)

                    total_images_found += 1
                    extracted_images.append({
                        "id": f"{short_hash}_img_{page_num}_{img_idx+1}",
                        "page": page_num,
                        "xref": xref,
                        "path": str(img_path),
                        "filename": img_filename,
                        "width": width,
                        "height": height,
                        "format": image_ext,
                        "pdf_name": pdf_path.name,
                        "pdf_hash": pdf_hash
                    })

                except Exception as e:
                    logger.warning(f"Erreur extraction image xref={xref} (Page {page_num}): {e}")

        doc.close()
        logger.info(f"Extraction terminée: {len(pages_text)} pages analysées, {len(extracted_images)} images conservées.")

        return {
            "pdf_name": pdf_path.name,
            "pdf_path": str(pdf_path),
            "pdf_hash": pdf_hash,
            "short_hash": short_hash,
            "total_pages": num_pages,
            "pages": pages_text,
            "images": extracted_images
        }
