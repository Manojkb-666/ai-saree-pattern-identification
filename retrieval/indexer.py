"""
FAISS Retrieval Indexer for Saree Design Recognition.
Builds, queries, and serializes dense vector similarity indexes using Inner Product (Cosine Similarity)
over L2-normalized 128-dimensional embeddings.
"""

from typing import List, Dict, Tuple, Optional, Any
from pathlib import Path
import json
import numpy as np
import faiss

class FAISSIndexer:
    def __init__(self, embedding_dim: int = 128, index_type: str = "IndexFlatIP"):
        """
        Args:
            embedding_dim: Dimension of embeddings (default: 128).
            index_type: FAISS index type. Default is 'IndexFlatIP' which computes inner product.
                        On L2-normalized vectors, Inner Product is exact Cosine Similarity.
        """
        self.embedding_dim = embedding_dim
        self.index_type = index_type

        if index_type == "IndexFlatIP":
            self.index = faiss.IndexFlatIP(embedding_dim)
        elif index_type == "IndexFlatL2":
            self.index = faiss.IndexFlatL2(embedding_dim)
        else:
            raise ValueError(f"Unsupported index_type: {index_type}. Use 'IndexFlatIP' or 'IndexFlatL2'.")

        self.metadata: List[Dict[str, Any]] = []

    def add(self, embeddings: np.ndarray, metadata: List[Dict[str, Any]]) -> None:
        """
        Adds normalized embeddings and aligned metadata to the index.
        
        Args:
            embeddings: Float32 array of shape (N, D).
            metadata: List of N metadata dicts (e.g. image_path, design_id, class_name).
        """
        if embeddings.dtype != np.float32:
            embeddings = embeddings.astype(np.float32)

        if embeddings.shape[1] != self.embedding_dim:
            raise ValueError(f"Expected embedding dimension {self.embedding_dim}, got {embeddings.shape[1]}")

        if len(embeddings) != len(metadata):
            raise ValueError(f"Mismatch: {len(embeddings)} embeddings vs {len(metadata)} metadata items.")

        # Ensure vectors are L2-normalized
        faiss.normalize_L2(embeddings)

        self.index.add(embeddings)
        self.metadata.extend(metadata)

    def search(
        self,
        query_embeddings: np.ndarray,
        top_k: int = 10
    ) -> Tuple[np.ndarray, np.ndarray, List[List[Dict[str, Any]]]]:
        """
        Queries top_k nearest neighbors for each query vector.
        
        Args:
            query_embeddings: Float32 array of shape (Q, D).
            top_k: Number of nearest neighbors to retrieve.
        
        Returns:
            Tuple of:
                - distances: Array of shape (Q, top_k) containing cosine similarity scores.
                - indices: Array of shape (Q, top_k) of neighbor indices.
                - results_meta: Nested list of metadata dicts for retrieved neighbors.
        """
        if query_embeddings.dtype != np.float32:
            query_embeddings = query_embeddings.astype(np.float32)

        if len(query_embeddings.shape) == 1:
            query_embeddings = query_embeddings.reshape(1, -1)

        faiss.normalize_L2(query_embeddings)

        k = min(top_k, self.index.ntotal)
        if k == 0:
            return np.empty((len(query_embeddings), 0)), np.empty((len(query_embeddings), 0), dtype=np.int64), []

        distances, indices = self.index.search(query_embeddings, k)

        results_meta = []
        for row in indices:
            row_meta = [self.metadata[idx] if idx != -1 else {} for idx in row]
            results_meta.append(row_meta)

        return distances, indices, results_meta

    def save(self, directory: str) -> None:
        """Serializes FAISS index and metadata to directory."""
        dir_path = Path(directory)
        dir_path.mkdir(parents=True, exist_ok=True)

        faiss.write_index(self.index, str(dir_path / "faiss.index"))
        with open(dir_path / "metadata.json", "w") as f:
            json.dump(self.metadata, f, indent=2)

    @classmethod
    def load(cls, directory: str) -> "FAISSIndexer":
        """Loads FAISS index and metadata from directory."""
        dir_path = Path(directory)
        index_path = dir_path / "faiss.index"
        meta_path = dir_path / "metadata.json"

        if not index_path.exists():
            raise FileNotFoundError(f"FAISS index not found: {index_path}")
        if not meta_path.exists():
            raise FileNotFoundError(f"Metadata not found: {meta_path}")

        index = faiss.read_index(str(index_path))
        with open(meta_path, "r") as f:
            metadata = json.load(f)

        indexer = cls(embedding_dim=index.d)
        indexer.index = index
        indexer.metadata = metadata
        return indexer

    @property
    def total_vectors(self) -> int:
        return self.index.ntotal
