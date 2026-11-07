import os
from pathlib import Path
from dotenv import load_dotenv

# Charger les variables depuis le fichier .env
load_dotenv()

class Settings:
    """Configuration centralisée pour l'application RAG Multimodal & Multi-Agent."""

    # Racine du projet
    BASE_DIR: Path = Path(__file__).resolve().parent.parent

    # Répertoires de données
    DATA_DIR: Path = BASE_DIR / os.getenv("DATA_DIR", "data")
    PDF_DIR: Path = BASE_DIR / os.getenv("PDF_DIR", "data/pdfs")
    IMAGE_DIR: Path = BASE_DIR / os.getenv("IMAGE_DIR", "data/images")
    CHROMA_DB_DIR: Path = BASE_DIR / os.getenv("CHROMA_DB_DIR", "data/chroma_db")

    # OpenCLIP configuration
    CLIP_MODEL_NAME: str = os.getenv("CLIP_MODEL_NAME", "ViT-B-32")
    CLIP_PRETRAINED: str = os.getenv("CLIP_PRETRAINED", "openai")
    EMBEDDING_DIM: int = 512

    # LLM & VLM configuration
    LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "openai").lower()
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    DEFAULT_TEXT_MODEL: str = os.getenv("DEFAULT_TEXT_MODEL", "gpt-4o-mini")
    DEFAULT_VISION_MODEL: str = os.getenv("DEFAULT_VISION_MODEL", "gpt-4o-mini")
    TEMPERATURE: float = 0.0

    # ChromaDB collection
    COLLECTION_NAME: str = "rag_multimodal_documents"

    # Paramètres de chunking
    CHUNK_SIZE: int = 60          # tokens / mots adaptés à la limite de 77 tokens de CLIP
    CHUNK_OVERLAP: int = 10

    def ensure_directories(self) -> None:
        """Garantit l'existence de tous les répertoires nécessaires."""
        for d in [self.DATA_DIR, self.PDF_DIR, self.IMAGE_DIR, self.CHROMA_DB_DIR]:
            d.mkdir(parents=True, exist_ok=True)

settings = Settings()
settings.ensure_directories()

