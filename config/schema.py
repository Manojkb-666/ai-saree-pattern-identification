from typing import List, Tuple, Optional
from pydantic import BaseModel, Field

class DataConfig(BaseModel):
    raw_dir: str
    processed_dir: str
    image_size: int = 224
    crop_scale: Tuple[float, float] = (0.8, 1.0)
    num_workers: int = 4
    batch_p: int = 8
    batch_k: int = 4
    split_ratio: dict = Field(default_factory=lambda: {"train": 0.70, "val": 0.15, "test": 0.15})

class ModelConfig(BaseModel):
    backbone: str = "convnext_tiny"
    pretrained: bool = True
    embedding_dim: int = 128
    projection_hidden_dim: int = 512
    dropout: float = 0.1
    normalize_embeddings: bool = True
    dual_view: bool = True

class LossConfig(BaseModel):
    supcon_weight: float = 1.0
    supcon_temperature: float = 0.07
    triplet_weight: float = 0.5
    triplet_margin: float = 0.3
    consistency_weight: float = 0.2
    aux_classification_weight: float = 0.3
    color_hn_weight: float = 0.1
    color_hn_margin: float = 0.1

class TrainingConfig(BaseModel):
    epochs: int = 25
    learning_rate: float = 0.0001
    weight_decay: float = 0.01
    lr_warmup_epochs: int = 3
    lr_min: float = 1e-6
    gradient_clip_norm: float = 1.0
    checkpoint_dir: str = "checkpoints"
    save_every_epochs: int = 5

class RetrievalConfig(BaseModel):
    index_type: str = "IndexFlatIP"
    top_k: int = 10

class VerificationConfig(BaseModel):
    similarity_metric: str = "cosine"
    default_threshold: float = 0.72

class AppConfig(BaseModel):
    seed: int = 42
    device: str = "cpu"
    data: DataConfig
    model: ModelConfig
    loss: LossConfig
    training: TrainingConfig
    retrieval: RetrievalConfig
    verification: VerificationConfig
