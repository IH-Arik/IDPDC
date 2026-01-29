"""
Basic usage example for IDPDC plant disease classification.
"""

import utils.clients
import utils.http_session
import utils.transport
import utils.session
import torch
from src.models import ModelFactory
from src.data import create_plant_village_dataloaders, TransformFactory
from src.training import Trainer
from src.evaluation import ModelEvaluator
from src.utils import config, logger


def main():
    """
    Basic usage example demonstrating the IDPDC pipeline.
    """
    logger.info("Starting IDPDC basic usage example")
    
    # Configuration
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    # Create model
    logger.info("Creating model...")
    model = ModelFactory.create_model(
        model_name='swin_t',
        num_classes=38,
        pretrained=True
    )
    
    # Print model info
    model_info = ModelFactory.get_model_info('swin_t')
    logger.info(f"Model: {model_info.get('name', 'Swin Transformer Tiny')}")
    logger.info(f"Parameters: {model_info.get('params', 'N/A')}")
    logger.info(f"FLOPS: {model_info.get('flops', 'N/A')}")
    
    # Create data transforms
    logger.info("Creating data transforms...")
    train_transform = TransformFactory.get_train_transforms(
        img_size=224,
        use_augmentation=True
    )
    val_transform = TransformFactory.get_val_transforms(img_size=224)
    
    # Note: Replace with actual data path
    data_path = "data/PlantVillage"
    
    # Create dataloaders (commented out as we don't have the data)
    """
    logger.info("Creating dataloaders...")
    train_loader, val_loader, test_loader, class_names = create_plant_village_dataloaders(
        data_path=data_path,
        train_transform=train_transform,
        val_transform=val_transform,
        batch_size=32,
        train_split=0.7,
        val_split=0.2,
        test_split=0.1
    )
    
    logger.info(f"Number of classes: {len(class_names)}")
    logger.info(f"Class names: {class_names[:5]}...")  # Show first 5 classes
    
    # Training configuration
    training_config = {
        'learning_rate': 5e-4,
        'weight_decay': 1e-4,
        'num_epochs': 30,
        'mixed_precision': True,
        'early_stopping_patience': 10
    }
    
    # Create trainer
    logger.info("Setting up trainer...")
    trainer = Trainer(model, train_loader, val_loader, training_config)
    
    # Train model
    logger.info("Starting training...")
    training_results = trainer.train(
        num_epochs=training_config['num_epochs'],
        save_dir='checkpoints'
    )
    
    logger.info(f"Training completed!")
    logger.info(f"Best validation accuracy: {training_results['best_val_acc']:.2f}%")
    logger.info(f"Training time: {training_results['training_time']/3600:.2f} hours")
    
    # Load best model for evaluation
    best_model_path = 'checkpoints/best_model.pth'
    trainer.load_checkpoint(best_model_path)
    
    # Evaluate model
    logger.info("Starting evaluation...")
    evaluator = ModelEvaluator(model, device)
    
    # Run multiple evaluations for statistical significance
    evaluation_results = evaluator.run_multiple_evaluations(
        test_loader,
        num_runs=5,
        class_names=class_names
    )
    
    # Print evaluation results
    stats_summary = evaluation_results['stats_summary']
    logger.info("Evaluation Results:")
    for metric, values in stats_summary.items():
        if isinstance(values, dict) and 'mean' in values:
            logger.info(f"  {metric}: {values['mean']:.4f} ± {values['std']:.4f}")
    
    # Save evaluation results
    evaluator.save_evaluation_results(
        evaluation_results,
        save_dir='results',
        class_names=class_names
    )
    
    logger.info("Basic usage example completed successfully!")
    """
    
    # Demo without actual data
    logger.info("Model creation and setup completed successfully!")
    logger.info("To run full training and evaluation:")
    logger.info("1. Download PlantVillage dataset")
    logger.info("2. Update data_path variable")
    logger.info("3. Uncomment the training/evaluation code")
    logger.info("4. Run the script")


if __name__ == "__main__":
    main()
