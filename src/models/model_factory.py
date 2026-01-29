"""
Model factory for creating various deep learning architectures.
"""

import torch
import torch.nn as nn
from torchvision import models
from typing import Dict, Any, Optional


class ModelFactory:
    """Factory class for creating different model architectures."""
    
    @staticmethod
    def create_model(model_name: str, num_classes: int = 38, pretrained: bool = True) -> nn.Module:
        """
        Create a model based on the specified architecture.
        
        Args:
            model_name (str): Name of the model architecture
            num_classes (int): Number of output classes
            pretrained (bool): Whether to use pretrained weights
        
        Returns:
            nn.Module: Created model
        """
        model_creators = {
            'resnet50': ModelFactory._create_resnet50,
            'resnet101': ModelFactory._create_resnet101,
            'efficientnet_b0': ModelFactory._create_efficientnet_b0,
            'efficientnet_b3': ModelFactory._create_efficientnet_b3,
            'vit_b_16': ModelFactory._create_vit_b_16,
            'swin_t': ModelFactory._create_swin_t,
        }
        
        if model_name not in model_creators:
            raise ValueError(f"Unknown model: {model_name}. Available models: {list(model_creators.keys())}")
        
        return model_creators[model_name](num_classes, pretrained)
    
    @staticmethod
    def _create_resnet50(num_classes: int, pretrained: bool) -> nn.Module:
        """Create ResNet-50 model."""
        model = models.resnet50(pretrained=pretrained)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    
    @staticmethod
    def _create_resnet101(num_classes: int, pretrained: bool) -> nn.Module:
        """Create ResNet-101 model."""
        model = models.resnet101(pretrained=pretrained)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    
    @staticmethod
    def _create_efficientnet_b0(num_classes: int, pretrained: bool) -> nn.Module:
        """Create EfficientNet-B0 model."""
        model = models.efficientnet_b0(pretrained=pretrained)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
        return model
    
    @staticmethod
    def _create_efficientnet_b3(num_classes: int, pretrained: bool) -> nn.Module:
        """Create EfficientNet-B3 model."""
        model = models.efficientnet_b3(pretrained=pretrained)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
        return model
    
    @staticmethod
    def _create_vit_b_16(num_classes: int, pretrained: bool) -> nn.Module:
        """Create Vision Transformer B-16 model."""
        model = models.vit_b_16(pretrained=pretrained)
        model.heads.head = nn.Linear(model.heads.head.in_features, num_classes)
        return model
    
    @staticmethod
    def _create_swin_t(num_classes: int, pretrained: bool) -> nn.Module:
        """Create Swin Transformer Tiny model."""
        model = models.swin_t(pretrained=pretrained)
        model.head = nn.Linear(model.head.in_features, num_classes)
        return model
    
    @staticmethod
    def get_model_info(model_name: str) -> Dict[str, Any]:
        """
        Get information about a specific model.
        
        Args:
            model_name (str): Name of the model
        
        Returns:
            Dict[str, Any]: Model information
        """
        model_info = {
            'resnet50': {
                'name': 'ResNet-50',
                'params': '25.6M',
                'flops': '4.1B',
                'top1_acc': '76.2%',
                'description': 'Deep residual network with 50 layers'
            },
            'resnet101': {
                'name': 'ResNet-101',
                'params': '44.5M',
                'flops': '7.9B',
                'top1_acc': '77.4%',
                'description': 'Deep residual network with 101 layers'
            },
            'efficientnet_b0': {
                'name': 'EfficientNet-B0',
                'params': '5.3M',
                'flops': '0.4B',
                'top1_acc': '77.1%',
                'description': 'Efficient CNN architecture with compound scaling'
            },
            'efficientnet_b3': {
                'name': 'EfficientNet-B3',
                'params': '12.2M',
                'flops': '1.8B',
                'top1_acc': '81.6%',
                'description': 'Efficient CNN architecture with compound scaling'
            },
            'vit_b_16': {
                'name': 'Vision Transformer B-16',
                'params': '86.6M',
                'flops': '17.6B',
                'top1_acc': '81.8%',
                'description': 'Vision Transformer with patch size 16x16'
            },
            'swin_t': {
                'name': 'Swin Transformer Tiny',
                'params': '28.3M',
                'flops': '4.5B',
                'top1_acc': '81.3%',
                'description': 'Hierarchical Vision Transformer with shifted windows'
            }
        }
        
        return model_info.get(model_name, {})
    
    @staticmethod
    def list_available_models() -> List[str]:
        """List all available model architectures."""
        return ['resnet50', 'resnet101', 'efficientnet_b0', 'efficientnet_b3', 'vit_b_16', 'swin_t']
