"""
Dataset utilities for plant disease classification.
"""

import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets
import os
from typing import Tuple, Optional


class DatasetManager:
    """Manager class for handling datasets."""
    
    def __init__(self, data_path: str, transform=None, target_transform=None):
        """
        Initialize dataset manager.
        
        Args:
            data_path (str): Path to the dataset
            transform: Transform to apply to images
            target_transform: Transform to apply to labels
        """
        self.data_path = data_path
        self.transform = transform
        self.target_transform = target_transform
        self.dataset = None
        
    def load_dataset(self) -> datasets.ImageFolder:
        """
        Load the dataset from the specified path.
        
        Returns:
            datasets.ImageFolder: Loaded dataset
        """
        if not os.path.exists(self.data_path):
            raise FileNotFoundError(f"Dataset path not found: {self.data_path}")
        
        self.dataset = datasets.ImageFolder(
            root=self.data_path,
            transform=self.transform,
            target_transform=self.target_transform
        )
        
        return self.dataset
    
    def get_class_names(self) -> list:
        """
        Get the class names from the dataset.
        
        Returns:
            list: List of class names
        """
        if self.dataset is None:
            self.load_dataset()
        
        return self.dataset.classes
    
    def get_class_to_idx(self) -> dict:
        """
        Get the class to index mapping.
        
        Returns:
            dict: Class to index mapping
        """
        if self.dataset is None:
            self.load_dataset()
        
        return self.dataset.class_to_idx
    
    def create_data_splits(self, 
                          train_split: float = 0.7,
                          val_split: float = 0.2,
                          test_split: float = 0.1,
                          random_seed: int = 42) -> Tuple[datasets.Subset, datasets.Subset, datasets.Subset]:
        """
        Create train/validation/test splits.
        
        Args:
            train_split (float): Proportion for training
            val_split (float): Proportion for validation
            test_split (float): Proportion for testing
            random_seed (int): Random seed for reproducibility
        
        Returns:
            Tuple: (train_dataset, val_dataset, test_dataset)
        """
        if self.dataset is None:
            self.load_dataset()
        
        # Validate splits
        total_split = train_split + val_split + test_split
        if abs(total_split - 1.0) > 1e-6:
            raise ValueError(f"Splits must sum to 1.0, got {total_split}")
        
        # Calculate split sizes
        total_size = len(self.dataset)
        train_size = int(train_split * total_size)
        val_size = int(val_split * total_size)
        test_size = total_size - train_size - val_size
        
        # Create splits
        torch.manual_seed(random_seed)
        train_dataset, val_dataset, test_dataset = random_split(
            self.dataset, [train_size, val_size, test_size]
        )
        
        return train_dataset, val_dataset, test_dataset
    
    def create_dataloaders(self,
                          train_dataset: datasets.Subset,
                          val_dataset: datasets.Subset,
                          test_dataset: datasets.Subset,
                          batch_size: int = 32,
                          num_workers: int = 4,
                          pin_memory: bool = True) -> Tuple[DataLoader, DataLoader, DataLoader]:
        """
        Create data loaders for train/val/test sets.
        
        Args:
            train_dataset: Training dataset
            val_dataset: Validation dataset
            test_dataset: Test dataset
            batch_size (int): Batch size
            num_workers (int): Number of worker processes
            pin_memory (bool): Whether to pin memory
        
        Returns:
            Tuple: (train_loader, val_loader, test_loader)
        """
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=True
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=False
        )
        
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=False
        )
        
        return train_loader, val_loader, test_loader
    
    def get_dataset_info(self) -> dict:
        """
        Get information about the dataset.
        
        Returns:
            dict: Dataset information
        """
        if self.dataset is None:
            self.load_dataset()
        
        class_counts = {}
        for _, class_idx in self.dataset.samples:
            class_name = self.dataset.classes[class_idx]
            class_counts[class_name] = class_counts.get(class_name, 0) + 1
        
        return {
            'total_samples': len(self.dataset),
            'num_classes': len(self.dataset.classes),
            'class_names': self.dataset.classes,
            'class_counts': class_counts,
            'class_distribution': {k: v/len(self.dataset) for k, v in class_counts.items()}
        }


def create_plant_village_dataloaders(data_path: str,
                                   train_transform,
                                   val_transform,
                                   batch_size: int = 32,
                                   train_split: float = 0.7,
                                   val_split: float = 0.2,
                                   test_split: float = 0.1,
                                   num_workers: int = 4,
                                   random_seed: int = 42) -> Tuple[DataLoader, DataLoader, DataLoader, list]:
    """
    Convenience function to create PlantVillage dataloaders.
    
    Args:
        data_path (str): Path to PlantVillage dataset
        train_transform: Training transforms
        val_transform: Validation/test transforms
        batch_size (int): Batch size
        train_split (float): Training split proportion
        val_split (float): Validation split proportion
        test_split (float): Test split proportion
        num_workers (int): Number of workers
        random_seed (int): Random seed
    
    Returns:
        Tuple: (train_loader, val_loader, test_loader, class_names)
    """
    # Create dataset manager
    dataset_manager = DatasetManager(data_path, transform=train_transform)
    
    # Load dataset and get splits
    dataset = dataset_manager.load_dataset()
    train_dataset, val_dataset, test_dataset = dataset_manager.create_data_splits(
        train_split=train_split,
        val_split=val_split,
        test_split=test_split,
        random_seed=random_seed
    )
    
    # Update transforms for validation and test sets
    val_dataset.dataset.transform = val_transform
    test_dataset.dataset.transform = val_transform
    
    # Create dataloaders
    train_loader, val_loader, test_loader = dataset_manager.create_dataloaders(
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        test_dataset=test_dataset,
        batch_size=batch_size,
        num_workers=num_workers
    )
    
    return train_loader, val_loader, test_loader, dataset_manager.get_class_names()
