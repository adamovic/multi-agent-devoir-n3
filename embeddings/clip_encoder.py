from pathlib import Path
from typing import List, Union, Optional
import torch
import open_clip
import numpy as np
from PIL import Image
from core.config import settings
from core.logger import logger


class CLIPEncoder:
    """
    Encodeur multimodal unifié texte/image basé sur OpenCLIP ViT-B-32.
    Garantit la projection dans le même espace latent (512 dimensions)
    et une normalisation L2 systématique pour la similarité cosinus.
    """

    _instance: Optional["CLIPEncoder"] = None

    def __new__(cls, *args, **kwargs):
        """Pattern Singleton pour éviter de recharger les poids en mémoire."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(
        self,
        model_name: Optional[str] = None,
        pretrained: Optional[str] = None,
        device: Optional[str] = None
    ):
        if getattr(self, "_initialized", False):
            return

        self.model_name = model_name or settings.CLIP_MODEL_NAME
        self.pretrained = pretrained or settings.CLIP_PRETRAINED
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        logger.info(f"Chargement du modèle OpenCLIP '{self.model_name}' ({self.pretrained}) sur {self.device}...")
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            self.model_name,
            pretrained=self.pretrained,
            device=self.device
        )
        self.model.eval()
        self.tokenizer = open_clip.get_tokenizer(self.model_name)
        self.dimension = settings.EMBEDDING_DIM
        self._initialized = True
        logger.info(f"Modèle OpenCLIP prêt. Dimension de sortie: {self.dimension}")

    @torch.inference_mode()
    def encode_text(self, texts: Union[str, List[str]], batch_size: int = 32) -> np.ndarray:
        """
        Encode un ou plusieurs textes en vecteurs L2-normalisés.

        Args:
            texts: Texte unique ou liste de textes
            batch_size: Taille des lots pour l'inférence

        Returns:
            np.ndarray de forme (N, dimension)
        """
        if isinstance(texts, str):
            texts = [texts]

        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)

        all_embeddings: List[np.ndarray] = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            tokens = self.tokenizer(batch).to(self.device)
            text_features = self.model.encode_text(tokens)
            # Normalisation L2
            text_features /= text_features.norm(dim=-1, keepdim=True)
            all_embeddings.append(text_features.cpu().numpy().astype(np.float32))

        return np.vstack(all_embeddings)

    @torch.inference_mode()
    def encode_image(
        self,
        images: Union[str, Path, Image.Image, List[Union[str, Path, Image.Image]]],
        batch_size: int = 16
    ) -> np.ndarray:
        """
        Encode une ou plusieurs images en vecteurs L2-normalisés.

        Args:
            images: Image(s) sous forme de chemin ou d'objet PIL
            batch_size: Taille des lots pour l'inférence

        Returns:
            np.ndarray de forme (N, dimension)
        """
        if not isinstance(images, list):
            images = [images]

        if not images:
            return np.empty((0, self.dimension), dtype=np.float32)

        all_embeddings: List[np.ndarray] = []

        for i in range(0, len(images), batch_size):
            batch = images[i:i + batch_size]
            tensors: List[torch.Tensor] = []

            for item in batch:
                if isinstance(item, (str, Path)):
                    with Image.open(item) as img:
                        img_tensor = self.preprocess(img.convert("RGB"))
                elif isinstance(item, Image.Image):
                    img_tensor = self.preprocess(item.convert("RGB"))
                else:
                    raise TypeError(f"Type d'image non supporté: {type(item)}")
                tensors.append(img_tensor)

            batch_tensor = torch.stack(tensors).to(self.device)
            image_features = self.model.encode_image(batch_tensor)
            # Normalisation L2
            image_features /= image_features.norm(dim=-1, keepdim=True)
            all_embeddings.append(image_features.cpu().numpy().astype(np.float32))

        return np.vstack(all_embeddings)

