"""
Data transforms for plant disease classification.
"""

import torch
from torchvision import transforms
from typing import Tuple


class TransformFactory:
    """Factory class for creating data transforms."""
    
    @staticmethod
    def get_train_transforms(img_size: int = 224, 
                           normalize_mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
                           normalize_std: Tuple[float, float, float] = (0.229, 0.224, 0.225),
                           use_augmentation: bool = True) -> transforms.Compose:
        """
        Create training transforms with optional data augmentation.
        
        Args:
            img_size (int): Target image size
            normalize_mean (tuple): Normalization mean values
            normalize_std (tuple): Normalization std values
            use_augmentation (bool): Whether to apply data augmentation
        
        Returns:
            transforms.Compose: Training transforms
        """
        transform_list = []
        
        # Resize
        transform_list.append(transforms.Resize((img_size, img_size)))
        
        if use_augmentation:
            # Data augmentation
            transform_list.extend([
                transforms.RandomRotation(degrees=30),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.1),  # Less likely for plant images
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
                transforms.RandomResizedCrop(img_size, scale=(0.8, 1.0), ratio=(0.9, 1.1)),
            ])
        else:
            transform_list.append(transforms.CenterCrop(img_size))
        
        # Convert to tensor and normalize
        transform_list.extend([
            transforms.ToTensor(),
            transforms.Normalize(mean=normalize_mean, std=normalize_std)
        ])
        
        return transforms.Compose(transform_list)
    
    @staticmethod
    def get_val_transforms(img_size: int = 224,
                         normalize_mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
                         normalize_std: Tuple[float, float, float] = (0.229, 0.224, 0.225)) -> transforms.Compose:
        """
        Create validation/test transforms (no augmentation).
        
        Args:
            img_size (int): Target image size
            normalize_mean (tuple): Normalization mean values
            normalize_std (tuple): Normalization std values
        
        Returns:
            transforms.Compose: Validation transforms
        """
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=normalize_mean, std=normalize_std)
        ])
    
    @staticmethod
    def get_inference_transforms(img_size: int = 224,
                               normalize_mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
                               normalize_std: Tuple[float, float, float] = (0.229, 0.224, 0.225)) -> transforms.Compose:
        """
        Create inference transforms.
        
        Args:
            img_size (int): Target image size
            normalize_mean (tuple): Normalization mean values
            normalize_std (tuple): Normalization std values
        
        Returns:
            transforms.Compose: Inference transforms
        """
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=normalize_mean, std=normalize_std)
        ])


class AdvancedTransforms:
    """Advanced transform options for specific use cases."""
    
    @staticmethod
    def get_strong_augmentation_transforms(img_size: int = 224) -> transforms.Compose:
        """
        Get transforms with strong augmentation for robust training.
        
        Args:
            img_size (int): Target image size
        
        Returns:
            transforms.Compose: Strong augmentation transforms
        """
        return transforms.Compose([
            transforms.Resize((img_size + 32, img_size + 32)),
            transforms.RandomCrop(img_size),
            transforms.RandomRotation(degrees=45),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.2),
            transforms.RandomApply([transforms.GaussianBlur(kernel_size=3)], p=0.3),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.2),
            transforms.RandomResizedCrop(img_size, scale=(0.7, 1.0), ratio=(0.8, 1.2)),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            transforms.RandomErasing(p=0.2, scale=(0.02, 0.1))
        ])
    
    @staticmethod
    def get_test_time_augmentation_transforms(img_size: int = 224) -> list:
        """
        Get transforms for test-time augmentation.
        
        Args:
            img_size (int): Target image size
        
        Returns:
            list: List of TTA transforms
        """
        base_transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
        ])
        
        tta_transforms = [
            base_transform,
            transforms.Compose([
                transforms.Resize((img_size, img_size)),
                transforms.RandomHorizontalFlip(p=1.0),
                transforms.ToTensor(),
                transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
            ]),
            transforms.Compose([
                transforms.Resize((img_size, img_size)),
                transforms.RandomRotation(degrees=15),
                transforms.ToTensor(),
                transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
            ])
        ]
        
        return tta_transforms
