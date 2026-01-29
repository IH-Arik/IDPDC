"""
Configuration settings for IDPDC plant disease classification.
"""

import os
from dataclasses import dataclass
from typing import List, Optional


@dataclass
class ModelConfig:
    """Model configuration parameters."""
    
    # Model architecture
    model_name: str = 'swin_t'  # Options: resnet50, resnet101, efficientnet_b0, efficientnet_b3, vit_b_16, swin_t
    num_classes: int = 38
    pretrained: bool = True
    
    # Training hyperparameters
    batch_size: int = 64
    num_epochs: int = 30
    learning_rate: float = 5e-4
    weight_decay: float = 1e-4
    
    # Image settings
    img_size: int = 224
    
    # Training optimization
    mixed_precision: bool = True
    gradient_clip_val: float = 1.0
    early_stopping_patience: int = 10
    
    # Model saving
    save_top_k: int = 3
    monitor_metric: str = 'val_accuracy'


@dataclass
class DataConfig:
    """Data processing configuration."""
    
    # Dataset paths
    data_path: str = "data/PlantVillage"
    output_path: str = "outputs"
    
    # Data splitting
    train_split: float = 0.7
    val_split: float = 0.2
    test_split: float = 0.1
    
    # Data augmentation
    use_augmentation: bool = True
    rotation_degrees: float = 30.0
    horizontal_flip: bool = True
    vertical_flip: bool = False
    brightness_jitter: float = 0.2
    contrast_jitter: float = 0.2
    
    # Normalization
    normalize_mean: List[float] = None
    normalize_std: List[float] = None
    
    def __post_init__(self):
        if self.normalize_mean is None:
            self.normalize_mean = [0.485, 0.456, 0.406]
        if self.normalize_std is None:
            self.normalize_std = [0.229, 0.224, 0.225]


@dataclass
class TrainingConfig:
    """Training configuration."""
    
    # Hardware
    device: str = 'auto'  # auto, cpu, cuda
    num_workers: int = 4
    pin_memory: bool = True
    
    # Logging
    log_interval: int = 10
    save_checkpoints: bool = True
    checkpoint_dir: str = "checkpoints"
    
    # Reproducibility
    random_seed: int = 42
    deterministic: bool = True


@dataclass
class EvaluationConfig:
    """Evaluation configuration."""
    
    # Testing parameters
    num_test_runs: int = 5
    confidence_level: float = 0.95
    robustness_testing: bool = False
    
    # Metrics to calculate
    metrics: List[str] = None
    
    # Visualization
    save_plots: bool = True
    plot_dir: str = "plots"
    
    # Results
    save_results: bool = True
    results_dir: str = "results"
    
    def __post_init__(self):
        if self.metrics is None:
            self.metrics = [
                'accuracy', 'precision', 'recall', 'f1_score',
                'roc_auc', 'confusion_matrix', 'classification_report'
            ]


@dataclass
class ProjectConfig:
    """Overall project configuration."""
    
    # Project info
    project_name: str = "IDPDC"
    version: str = "1.0.0"
    description: str = "Interpretable and Lightweight EfficientViT-Based Framework for Plant Disease Classification"
    
    # Paths
    root_dir: str = os.getcwd()
    src_dir: str = "src"
    data_dir: str = "data"
    models_dir: str = "models"
    logs_dir: str = "logs"
    
    # Sub-configurations
    model: ModelConfig = ModelConfig()
    data: DataConfig = DataConfig()
    training: TrainingConfig = TrainingConfig()
    evaluation: EvaluationConfig = EvaluationConfig()
    
    def __post_init__(self):
        # Create absolute paths
        self.src_dir = os.path.join(self.root_dir, self.src_dir)
        self.data_dir = os.path.join(self.root_dir, self.data_dir)
        self.models_dir = os.path.join(self.root_dir, self.models_dir)
        self.logs_dir = os.path.join(self.root_dir, self.logs_dir)


# Global configuration instance
config = ProjectConfig()
