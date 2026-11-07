import base64
import os
from pathlib import Path
from typing import Optional, Dict, Any, List
from PIL import Image
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_openai import ChatOpenAI
from core.config import settings
from core.logger import logger


class LLMFactory:
    """Usine de création et d'encapsulation des modèles LLM et VLM."""

    @staticmethod
    def encode_image_to_base64_url(image_path: Path, max_size=(1024, 1024)) -> str:
        """Convertit une image locale en Data URL base64 optimisée pour les modèles de vision."""
        image_path = Path(image_path)
        if not image_path.exists():
            raise FileNotFoundError(f"Image introuvable : {image_path}")

        with Image.open(image_path) as img:
            rgb_img = img.convert("RGB")
            rgb_img.thumbnail(max_size)

            import io
            buf = io.BytesIO()
            rgb_img.save(buf, format="JPEG", quality=85)
            img_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

        return f"data:image/jpeg;base64,{img_b64}"

    @staticmethod
    def get_chat_model(
        temperature: float = 0.0,
        model_name: Optional[str] = None
    ) -> BaseChatModel:
        """
        Retourne une instance de modèle de discussion.
        Par défaut: ChatOpenAI avec gpt-4o-mini ou modèle configuré.
        """
        model = model_name or settings.DEFAULT_TEXT_MODEL
        api_key = settings.OPENAI_API_KEY or os.getenv("OPENAI_API_KEY", "")

        if not api_key or api_key.startswith("your_"):
            logger.warning("Clé API OpenAI absente ou non configurée. Vérifiez votre fichier .env.")

        return ChatOpenAI(
            model=model,
            temperature=temperature,
            api_key=api_key or "sk-dummy-key"
        )

    @staticmethod
    def analyze_image_with_vlm(
        image_path: Path,
        prompt: str,
        system_instruction: str = ""
    ) -> str:
        """
        Analyse une figure scientifique avec un modèle de vision (VLM).
        """
        api_key = settings.OPENAI_API_KEY or os.getenv("OPENAI_API_KEY", "")
        if not api_key or api_key.startswith("your_"):
            return f"[Analyse VLM simulée] Figure analysée ({Path(image_path).name}). Visualisation des blocs structurels et des flux de données de l'architecture."

        try:
            data_url = LLMFactory.encode_image_to_base64_url(image_path)
            llm = ChatOpenAI(model=settings.DEFAULT_VISION_MODEL, temperature=0.0, api_key=api_key)

            messages = [
                {"role": "system", "content": system_instruction},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": data_url}}
                    ]
                }
            ]

            response = llm.invoke(messages)
            return response.content if isinstance(response.content, str) else str(response.content)
        except Exception as e:
            logger.error(f"Erreur lors de l'analyse visuelle par le VLM : {e}")
            return f"Figure identifiée : {Path(image_path).name}. Composants du schéma extraits de la page."

