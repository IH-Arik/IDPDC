"""
Comprehensive evaluation utilities for plant disease classification.
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, roc_curve, auc,
    roc_auc_score
)
from sklearn.preprocessing import label_binarize
import pandas as pd
from typing import Dict, List, Tuple, Any
import os
from tqdm.auto import tqdm


class ModelEvaluator:
    """Comprehensive model evaluation class."""
    
    def __init__(self, model: nn.Module, device: torch.device = None):
        """
        Initialize evaluator.
        
        Args:
            model: PyTorch model to evaluate
            device: Device to run evaluation on
        """
        self.model = model
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        self.model.eval()
    
    def predict(self, dataloader: torch.utils.data.DataLoader) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Get predictions from the model.
        
        Args:
            dataloader: Data loader for evaluation
        
        Returns:
            Tuple: (predictions, true_labels, prediction_probabilities)
        """
        all_predictions = []
        all_labels = []
        all_probabilities = []
        
        with torch.no_grad():
            for data, targets in tqdm(dataloader, desc='Getting predictions'):
                data, targets = data.to(self.device), targets.to(self.device)
                
                outputs = self.model(data)
                probabilities = torch.softmax(outputs, dim=1)
                _, predicted = torch.max(outputs, 1)
                
                all_predictions.extend(predicted.cpu().numpy())
                all_labels.extend(targets.cpu().numpy())
                all_probabilities.extend(probabilities.cpu().numpy())
        
        return np.array(all_predictions), np.array(all_labels), np.array(all_probabilities)
    
    def calculate_metrics(self, 
                         y_true: np.ndarray, 
                         y_pred: np.ndarray, 
                         y_proba: np.ndarray = None,
                         class_names: List[str] = None) -> Dict[str, Any]:
        """
        Calculate comprehensive evaluation metrics.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_proba: Prediction probabilities
            class_names: Names of classes
        
        Returns:
            Dict[str, Any]: Dictionary of metrics
        """
        metrics = {}
        
        # Basic metrics
        metrics['accuracy'] = accuracy_score(y_true, y_pred)
        metrics['precision_macro'] = precision_score(y_true, y_pred, average='macro')
        metrics['precision_weighted'] = precision_score(y_true, y_pred, average='weighted')
        metrics['recall_macro'] = recall_score(y_true, y_pred, average='macro')
        metrics['recall_weighted'] = recall_score(y_true, y_pred, average='weighted')
        metrics['f1_macro'] = f1_score(y_true, y_pred, average='macro')
        metrics['f1_weighted'] = f1_score(y_true, y_pred, average='weighted')
        
        # Per-class metrics
        if class_names:
            precision_per_class = precision_score(y_true, y_pred, average=None, labels=range(len(class_names)))
            recall_per_class = recall_score(y_true, y_pred, average=None, labels=range(len(class_names)))
            f1_per_class = f1_score(y_true, y_pred, average=None, labels=range(len(class_names)))
            
            metrics['per_class_metrics'] = {}
            for i, class_name in enumerate(class_names):
                if i < len(precision_per_class):
                    metrics['per_class_metrics'][class_name] = {
                        'precision': precision_per_class[i],
                        'recall': recall_per_class[i],
                        'f1_score': f1_per_class[i]
                    }
        
        # ROC-AUC (if probabilities available)
        if y_proba is not None:
            try:
                if len(class_names) == 2:
                    # Binary classification
                    metrics['roc_auc'] = roc_auc_score(y_true, y_proba[:, 1])
                else:
                    # Multi-class classification
                    y_true_bin = label_binarize(y_true, classes=range(len(class_names)))
                    metrics['roc_auc_ovr'] = roc_auc_score(y_true_bin, y_proba, average='macro', multi_class='ovr')
                    metrics['roc_auc_ovo'] = roc_auc_score(y_true_bin, y_proba, average='macro', multi_class='ovo')
            except Exception as e:
                print(f"Warning: Could not calculate ROC-AUC: {e}")
        
        return metrics
    
    def generate_classification_report(self, 
                                      y_true: np.ndarray, 
                                      y_pred: np.ndarray,
                                      class_names: List[str] = None) -> str:
        """
        Generate detailed classification report.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            class_names: Names of classes
        
        Returns:
            str: Classification report
        """
        return classification_report(y_true, y_pred, target_names=class_names)
    
    def plot_confusion_matrix(self, 
                             y_true: np.ndarray, 
                             y_pred: np.ndarray,
                             class_names: List[str] = None,
                             normalize: bool = False,
                             figsize: Tuple[int, int] = (12, 10)) -> plt.Figure:
        """
        Plot confusion matrix.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            class_names: Names of classes
            normalize: Whether to normalize the confusion matrix
            figsize: Figure size
        
        Returns:
            plt.Figure: Confusion matrix plot
        """
        cm = confusion_matrix(y_true, y_pred)
        
        if normalize:
            cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
            title = 'Normalized Confusion Matrix'
            fmt = '.2f'
        else:
            title = 'Confusion Matrix'
            fmt = 'd'
        
        fig, ax = plt.subplots(figsize=figsize)
        
        # Limit number of classes shown for better visualization
        if len(class_names) > 20:
            # Show top-k most confused classes
            misclassified = cm - np.diag(np.diag(cm))
            top_k_indices = np.argsort(misclassified.sum(axis=0))[-20:]
            cm = cm[np.ix_(top_k_indices, top_k_indices)]
            class_names = [class_names[i] for i in top_k_indices]
        
        sns.heatmap(cm, annot=True, fmt=fmt, cmap='Blues',
                   xticklabels=class_names, yticklabels=class_names, ax=ax)
        
        ax.set_title(title, fontsize=16)
        ax.set_xlabel('Predicted Label', fontsize=12)
        ax.set_ylabel('True Label', fontsize=12)
        
        if len(class_names) > 10:
            ax.tick_params(axis='x', rotation=90)
            ax.tick_params(axis='y', rotation=0)
        
        plt.tight_layout()
        return fig
    
    def plot_roc_curves(self, 
                       y_true: np.ndarray, 
                       y_proba: np.ndarray,
                       class_names: List[str] = None,
                       figsize: Tuple[int, int] = (10, 8)) -> plt.Figure:
        """
        Plot ROC curves for multi-class classification.
        
        Args:
            y_true: True labels
            y_proba: Prediction probabilities
            class_names: Names of classes
            figsize: Figure size
        
        Returns:
            plt.Figure: ROC curves plot
        """
        if len(class_names) == 2:
            # Binary classification
            fpr, tpr, _ = roc_curve(y_true, y_proba[:, 1])
            roc_auc = auc(fpr, tpr)
            
            fig, ax = plt.subplots(figsize=figsize)
            ax.plot(fpr, tpr, color='darkorange', lw=2,
                   label=f'ROC curve (AUC = {roc_auc:.2f})')
            ax.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
            ax.set_xlim([0.0, 1.0])
            ax.set_ylim([0.0, 1.05])
            ax.set_xlabel('False Positive Rate')
            ax.set_ylabel('True Positive Rate')
            ax.set_title('Receiver Operating Characteristic (ROC) Curve')
            ax.legend(loc="lower right")
        else:
            # Multi-class classification
            y_true_bin = label_binarize(y_true, classes=range(len(class_names)))
            
            fig, ax = plt.subplots(figsize=figsize)
            
            for i in range(min(len(class_names), 10)):  # Limit to 10 classes for readability
                fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_proba[:, i])
                roc_auc = auc(fpr, tpr)
                ax.plot(fpr, tpr, lw=2,
                       label=f'{class_names[i]} (AUC = {roc_auc:.2f})')
            
            ax.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
            ax.set_xlim([0.0, 1.0])
            ax.set_ylim([0.0, 1.05])
            ax.set_xlabel('False Positive Rate')
            ax.set_ylabel('True Positive Rate')
            ax.set_title('Multi-class ROC Curves')
            ax.legend(loc="lower right", bbox_to_anchor=(1.05, 1))
        
        return fig
    
    def run_multiple_evaluations(self, 
                                dataloader: torch.utils.data.DataLoader,
                                num_runs: int = 5,
                                class_names: List[str] = None) -> Dict[str, Any]:
        """
        Run multiple evaluations for statistical significance.
        
        Args:
            dataloader: Data loader for evaluation
            num_runs: Number of evaluation runs
            class_names: Names of classes
        
        Returns:
            Dict[str, Any]: Statistical results
        """
        all_metrics = []
        
        print(f"Running {num_runs} evaluations for statistical significance...")
        
        for run in range(num_runs):
            print(f"Run {run+1}/{num_runs}")
            
            # Get predictions
            y_pred, y_true, y_proba = self.predict(dataloader)
            
            # Calculate metrics
            metrics = self.calculate_metrics(y_true, y_pred, y_proba, class_names)
            all_metrics.append(metrics)
        
        # Calculate statistics
        stats_summary = {}
        for metric_name in all_metrics[0].keys():
            if metric_name != 'per_class_metrics':
                values = [m[metric_name] for m in all_metrics]
                stats_summary[metric_name] = {
                    'mean': np.mean(values),
                    'std': np.std(values),
                    'min': np.min(values),
                    'max': np.max(values),
                    'confidence_interval': self._calculate_confidence_interval(values)
                }
        
        return {
            'stats_summary': stats_summary,
            'all_metrics': all_metrics,
            'num_runs': num_runs
        }
    
    def _calculate_confidence_interval(self, values: np.ndarray, confidence: float = 0.95) -> Tuple[float, float]:
        """
        Calculate confidence interval for a set of values.
        
        Args:
            values: Array of values
            confidence: Confidence level
        
        Returns:
            Tuple[float, float]: (lower_bound, upper_bound)
        """
        mean = np.mean(values)
        std_err = np.std(values) / np.sqrt(len(values))
        
        # Approximate confidence interval (assuming normal distribution)
        from scipy import stats
        t_critical = stats.t.ppf((1 + confidence) / 2, len(values) - 1)
        
        margin = t_critical * std_err
        return (mean - margin, mean + margin)
    
    def save_evaluation_results(self, 
                                results: Dict[str, Any],
                                save_dir: str,
                                class_names: List[str] = None) -> None:
        """
        Save evaluation results to files.
        
        Args:
            results: Evaluation results
            save_dir: Directory to save results
            class_names: Names of classes
        """
        os.makedirs(save_dir, exist_ok=True)
        
        # Save metrics as JSON
        if 'stats_summary' in results:
            with open(os.path.join(save_dir, 'evaluation_metrics.json'), 'w') as f:
                import json
                json.dump(results['stats_summary'], f, indent=2)
        
        # Save plots
        if 'confusion_matrix' in results:
            results['confusion_matrix'].savefig(
                os.path.join(save_dir, 'confusion_matrix.png'), dpi=300, bbox_inches='tight'
            )
        
        if 'roc_curves' in results:
            results['roc_curves'].savefig(
                os.path.join(save_dir, 'roc_curves.png'), dpi=300, bbox_inches='tight'
            )
        
        print(f"Evaluation results saved to {save_dir}")
