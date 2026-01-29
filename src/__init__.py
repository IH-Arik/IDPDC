"""
IDPDC: Interpretable and Lightweight EfficientViT-Based Framework for Plant Disease Classification.

This package provides tools for plant disease classification using modern deep learning architectures
with interpretability techniques.
"""

__version__ = "1.0.0"
__author__ = "Research Team"
__email__ = "research@example.com"

from .models.model_factory import ModelFactory
from .data.dataset import DatasetManager, create_plant_village_dataloaders
from .data.transforms import TransformFactory, AdvancedTransforms
from .training.trainer import Trainer
from .evaluation.evaluator import ModelEvaluator
from .utils.config import config
from .utils.logger import logger

__all__ = [
    "ModelFactory",
    "DatasetManager",
    "create_plant_village_dataloaders",
    "TransformFactory",
    "AdvancedTransforms",
    "Trainer",
    "ModelEvaluator",
    "config",
    "logger"
]
