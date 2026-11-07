import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from extraction.pdf_extractor import PDFExtractor
from extraction.text_splitter import TextSplitter
from core.config import settings

def test_pdf_extraction():
    pdf_path = settings.PDF_DIR / "attention is all you need.pdf"
    assert pdf_path.exists(), f"PDF non trouvé: {pdf_path}"

    extractor = PDFExtractor()
    extracted = extractor.extract(pdf_path)

    assert extracted["total_pages"] == 11
    assert len(extracted["pages"]) == 11
    assert len(extracted["images"]) >= 2
    assert len(extracted["pdf_hash"]) == 64

    splitter = TextSplitter(chunk_size_words=50, overlap_words=10)
    chunks = splitter.split_document(extracted)
    assert len(chunks) > 50
    assert chunks[0]["type"] == "texte"
    print("test_pdf_extraction: PASSED")

if __name__ == "__main__":
    test_pdf_extraction()
