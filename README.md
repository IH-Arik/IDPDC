# IDPDC: Interpretable and Lightweight EfficientViT-Based Framework for Plant Disease Classification

[![Python Version](https://img.shields.io/badge/python-3.8%2B-blue.svg)](https://python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Status: Research](https://img.shields.io/badge/status-research-orange.svg)](https://github.com/IH-Arik/IDPDC)

## Overview

This repository contains the implementation of **IDPDC: Interpretable and Lightweight EfficientViT-Based Framework for Plant Disease Classification**. The project focuses on developing efficient, interpretable deep learning models for accurate plant disease identification using the PlantVillage dataset.

## Key Features

- **Multiple Architectures**: Support for ResNet, EfficientNet, Vision Transformer, and Swin Transformer
- **EfficientViT Integration**: Lightweight and efficient vision transformer models
- **Advanced Training**: Mixed precision training, gradient clipping, early stopping
- **Comprehensive Evaluation**: Statistical significance testing with multiple runs
- **Professional Structure**: Industry-standard code organization
- **Reproducible Research**: Configurable experiments with comprehensive logging

## Project Structure

```
IDPDC/
├── src/                          # Source code
│   ├── models/                   # Model architectures
│   │   └── model_factory.py     # Factory for creating various models
│   ├── data/                     # Data processing
│   │   ├── dataset.py          # Dataset management utilities
│   │   └── transforms.py       # Data transforms and augmentation
│   ├── training/                 # Training pipeline
│   │   └── trainer.py          # Training utilities and callbacks
│   ├── evaluation/               # Model evaluation
│   │   └── evaluator.py        # Comprehensive evaluation metrics
│   └── utils/                   # Utilities
│       ├── config.py           # Configuration management
│       └── logger.py           # Logging utilities
├── notebooks/                    # Research notebooks
│   └── idpdc.ipynb            # Main analysis notebook
├── examples/                     # Usage examples
├── tests/                        # Unit tests
├── docs/                         # Documentation
├── configs/                      # Configuration files
├── requirements.txt              # Python dependencies
├── setup.py                      # Package setup
└── README.md                     # This file
```

## Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/IH-Arik/IDPDC.git
cd IDPDC

# Install dependencies
pip install -r requirements.txt

# Install the package (optional)
pip install -e .
```

### Basic Usage

```python
from src.models import ModelFactory
from src.data import create_plant_village_dataloaders, TransformFactory
from src.training import Trainer
from src.evaluation import ModelEvaluator

# Create model
model = ModelFactory.create_model('swin_t', num_classes=38, pretrained=True)

# Create data transforms
train_transform = TransformFactory.get_train_transforms(img_size=224, use_augmentation=True)
val_transform = TransformFactory.get_val_transforms(img_size=224)

# Create dataloaders
train_loader, val_loader, test_loader, class_names = create_plant_village_dataloaders(
    data_path='data/PlantVillage',
    train_transform=train_transform,
    val_transform=val_transform,
    batch_size=32
)

# Train model
trainer = Trainer(model, train_loader, val_loader, config={'learning_rate': 5e-4})
results = trainer.train(num_epochs=30)

# Evaluate model
evaluator = ModelEvaluator(model)
evaluation_results = evaluator.run_multiple_evaluations(test_loader, num_runs=5)
```

## Supported Models

The framework supports multiple state-of-the-art architectures:

| Model | Parameters | FLOPS | Top-1 Acc | Description |
|-------|------------|-------|-----------|-------------|
| ResNet-50 | 25.6M | 4.1B | 76.2% | Deep residual network |
| ResNet-101 | 44.5M | 7.9B | 77.4% | Deep residual network (101 layers) |
| EfficientNet-B0 | 5.3M | 0.4B | 77.1% | Efficient CNN with compound scaling |
| EfficientNet-B3 | 12.2M | 1.8B | 81.6% | Efficient CNN with compound scaling |
| Vision Transformer B-16 | 86.6M | 17.6B | 81.8% | Vision Transformer with patch size 16x16 |
| Swin Transformer Tiny | 28.3M | 4.5B | 81.3% | Hierarchical Vision Transformer |

## Data Processing Pipeline

### Dataset
- **PlantVillage Dataset**: 43,444 training + 10,861 validation images
- **Classes**: 38 plant disease categories
- **Split**: 70% train, 20% validation, 10% test

### Data Augmentation
- Random rotation (±30 degrees)
- Horizontal and vertical flipping
- Color jitter (brightness, contrast, saturation)
- Random resized cropping
- Gaussian blur (optional)
- Random erasing (optional)

### Normalization
- ImageNet statistics: mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
- Configurable for custom datasets

## Training Features

### Optimization
- **Optimizer**: AdamW with weight decay
- **Learning Rate**: Cosine annealing scheduler
- **Mixed Precision**: Automatic Mixed Precision (AMP) for faster training
- **Gradient Clipping**: Prevents gradient explosion
- **Early Stopping**: Prevents overfitting

### Monitoring
- Training and validation loss/accuracy tracking
- Learning rate scheduling
- Checkpoint saving (best model)
- Comprehensive logging

## Evaluation Metrics

### Primary Metrics
- Accuracy, Precision, Recall, F1-Score
- ROC-AUC (binary and multi-class)
- Per-class performance analysis

### Statistical Analysis
- Multiple evaluation runs for statistical significance
- Confidence intervals
- Standard deviation analysis
- Robustness testing (optional)

### Visualization
- Confusion matrices (normalized and absolute)
- ROC curves (multi-class)
- Training history plots
- Per-class performance charts

## Configuration

The project uses a centralized configuration system:

```python
from src.utils import config

# Access configuration
print(config.model.model_name)        # 'swin_t'
print(config.model.num_classes)        # 38
print(config.data.img_size)           # 224
print(config.training.batch_size)      # 64
print(config.evaluation.num_test_runs) # 5
```

### Key Configuration Options

```python
# Model configuration
config.model.model_name = 'efficientnet_b3'
config.model.pretrained = True
config.model.num_classes = 38

# Training configuration
config.training.learning_rate = 1e-4
config.training.batch_size = 32
config.training.mixed_precision = True

# Evaluation configuration
config.evaluation.num_test_runs = 10
config.evaluation.confidence_level = 0.95
```

## Research Notebooks

The main research analysis is available in `notebooks/idpdc.ipynb`, containing:

- Complete experimental setup
- Model training and evaluation
- Statistical analysis
- Results visualization
- Comparative studies

## Development

### Running Tests

```bash
# Install development dependencies
pip install -e ".[dev]"

# Run tests
pytest tests/
```

### Code Style

```bash
# Format code
black src/

# Lint code
flake8 src/
```

## Citation

If you use this code in your research, please cite:

```bibtex
@software{idpdc_2024,
  title={IDPDC: Interpretable and Lightweight EfficientViT-Based Framework for Plant Disease Classification},
  author={Research Team},
  year={2024},
  url={https://github.com/IH-Arik/IDPDC}
}
```

## Contributing

We welcome contributions! Please:

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- PlantVillage dataset providers
- PyTorch and torchvision teams
- Medical and agricultural research community
- Open-source contributors

## Contact

For questions or collaborations:
- Email: ittesafarik@gmail.com
- GitHub Issues: [Create an issue](https://github.com/IH-Arik/IDPDC/issues)

---

**Note**: This repository contains the implementation code for research purposes. The research paper describing the methodology and results is currently under review for publication.
