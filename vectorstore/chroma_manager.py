from pathlib import Path
from typing import List, Dict, Any, Optional
import numpy as np
import chromadb
from chromadb.config import Settings as ChromaSettings
from core.config import settings
from core.logger import logger


class ChromaManager:
    """Gestionnaire de persistance et de requêtage pour ChromaDB."""

    _instance: Optional["ChromaManager"] = None

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self, db_path: Optional[Path] = None, collection_name: Optional[str] = None):
        if getattr(self, "_initialized", False):
            return

        self.db_path = db_path or settings.CHROMA_DB_DIR
        self.db_path.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name or settings.COLLECTION_NAME

        logger.info(f"Connexion à ChromaDB PersistentClient : {self.db_path}")
        self.client = chromadb.PersistentClient(path=str(self.db_path))

        # Création ou récupération de la collection avec distance cosinus
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"}
        )
        self._initialized = True
        logger.info(f"Collection ChromaDB '{self.collection_name}' prête. Éléments actuels : {self.collection.count()}")

    def add_records(
        self,
        ids: List[str],
        embeddings: np.ndarray,
        documents: List[str],
        metadatas: List[Dict[str, Any]]
    ) -> None:
        """Ajoute ou met à jour des enregistrements dans ChromaDB."""
        if not ids:
            return

        # Chroma attend des listes de float pour les embeddings
        embeddings_list = embeddings.tolist() if isinstance(embeddings, np.ndarray) else embeddings

        # Upsert pour éviter les collisions et supporter les réindexations
        self.collection.upsert(
            ids=ids,
            embeddings=embeddings_list,
            documents=documents,
            metadatas=metadatas
        )
        logger.info(f"{len(ids)} éléments insérés/mis à jour dans ChromaDB.")

    def search(
        self,
        query_embedding: np.ndarray,
        k: int = 5,
        type_filter: Optional[str] = None,
        pdf_filter: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        Recherche par similarité cosinus dans la collection.

        Args:
            query_embedding: Vecteur de dimension 512
            k: Nombre de résultats à renvoyer
            type_filter: "texte", "image", ou None pour tous
            pdf_filter: Hash ou nom de fichier pour cibler un PDF spécifique

        Returns:
            Liste de résultats structurés ordonnés par pertinence.
        """
        where_clause = {}
        if type_filter and type_filter in ["texte", "image"]:
            where_clause["type"] = type_filter
        if pdf_filter:
            where_clause["pdf_name"] = pdf_filter

        query_emb_list = query_embedding.tolist()
        if len(query_embedding.shape) == 1:
            query_emb_list = [query_emb_list]

        kwargs: Dict[str, Any] = {
            "query_embeddings": query_emb_list,
            "n_results": max(1, k),
            "include": ["documents", "metadatas", "distances"]
        }
        if where_clause:
            kwargs["where"] = where_clause

        response = self.collection.query(**kwargs)

        results: List[Dict[str, Any]] = []
        if not response or not response.get("ids") or not response["ids"][0]:
            return results

        ids = response["ids"][0]
        docs = response["documents"][0] if response.get("documents") else [""] * len(ids)
        metas = response["metadatas"][0] if response.get("metadatas") else [{}] * len(ids)
        distances = response["distances"][0] if response.get("distances") else [1.0] * len(ids)

        for item_id, doc, meta, dist in zip(ids, docs, metas, distances):
            # Pour la métrique cosine dans ChromaDB: distance = 1 - similarité_cosinus
            # Donc similarité = 1 - distance
            similarity = round(max(0.0, 1.0 - float(dist)), 4)
            results.append({
                "id": item_id,
                "document": doc,
                "metadata": meta,
                "distance": round(float(dist), 4),
                "similarity": similarity,
                "type": meta.get("type", "inconnu"),
                "page": meta.get("page", -1),
                "source": meta.get("source", "")
            })

        return results

    def is_document_indexed(self, pdf_hash: str) -> bool:
        """Vérifie si un document avec ce hash SHA-256 existe déjà."""
        sample = self.collection.get(
            where={"pdf_hash": pdf_hash},
            limit=1
        )
        return bool(sample and sample.get("ids") and len(sample["ids"]) > 0)

    def delete_document(self, pdf_hash: str) -> int:
        """Supprime tous les chunks et images d'un PDF spécifique."""
        existing = self.collection.get(where={"pdf_hash": pdf_hash})
        if existing and existing.get("ids"):
            ids_to_del = existing["ids"]
            self.collection.delete(ids=ids_to_del)
            logger.info(f"{len(ids_to_del)} éléments supprimés pour pdf_hash={pdf_hash}")
            return len(ids_to_del)
        return 0

    def get_stats(self) -> Dict[str, Any]:
        """Retourne les métriques actuelles de la base vectorielle."""
        total = self.collection.count()
        text_count = 0
        img_count = 0
        indexed_docs = set()

        if total > 0:
            all_meta = self.collection.get(include=["metadatas"])
            if all_meta and all_meta.get("metadatas"):
                for m in all_meta["metadatas"]:
                    if m.get("type") == "texte":
                        text_count += 1
                    elif m.get("type") == "image":
                        img_count += 1
                    if "pdf_name" in m:
                        indexed_docs.add(m["pdf_name"])

        return {
            "total_records": total,
            "text_chunks": text_count,
            "images": img_count,
            "unique_documents": list(indexed_docs),
            "collection_name": self.collection_name
        }

