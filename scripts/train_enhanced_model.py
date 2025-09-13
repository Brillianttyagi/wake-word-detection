#!/usr/bin/env python3
"""
Enhanced training script using attention model, focal loss, and ensemble methods.
Designed to achieve better than 90% accuracy with reduced false positives.
"""

import os
import sys
import torch
import numpy as np
from pathlib import Path
import time
import argparse

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from utils.audio_preprocessing import create_dataset
from utils.model import create_model
from utils.advanced_training import (
    AdvancedTrainer, EarlyStopping, create_advanced_optimizer, create_lr_scheduler
)
from utils.ensemble import ModelEnsembleTrainer, EnsembleModel
from utils.logger import get_logger

def main():
    parser = argparse.ArgumentParser(description='Train enhanced keyword detection model')
    parser.add_argument('--model-type', choices=['standard', 'compact', 'attention'], 
                       default='attention', help='Model architecture to use')
    parser.add_argument('--loss-type', choices=['focal', 'label_smooth', 'confidence', 'ce'], 
                       default='focal', help='Loss function to use')
    parser.add_argument('--epochs', type=int, default=150, help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=32, help='Batch size')
    parser.add_argument('--learning-rate', type=float, default=0.0005, help='Learning rate')
    parser.add_argument('--use-ensemble', action='store_true', help='Train ensemble of models')
    parser.add_argument('--data-dir', type=str, default='data', help='Data directory')
    
    args = parser.parse_args()
    
    # Set up paths
    data_dir = Path(__file__).parent.parent / args.data_dir
    models_dir = Path(__file__).parent.parent / "models"
    models_dir.mkdir(exist_ok=True)
    
    # Check data availability
    if not (data_dir / "aipoc").exists() or not (data_dir / "other").exists():
        print("Error: Training data not found!")
        print("Please run 'python scripts/collect_data.py' first to collect training samples.")
        return
    
    print("=== ENHANCED KEYWORD DETECTION MODEL TRAINING ===")
    print(f"Model type: {args.model_type}")
    print(f"Loss function: {args.loss_type}")
    print(f"Epochs: {args.epochs}")
    print(f"Using ensemble: {args.use_ensemble}")
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Initialize logging
    logger = get_logger()
    
    # Prepare enhanced dataset with more augmentation
    print("\n=== PREPARING ENHANCED DATASET ===")
    dataset = create_dataset(data_dir, test_split=0.25, augment=True)  # More test data
    
    # Create data loaders with larger validation set
    from torch.utils.data import DataLoader, TensorDataset
    
    # Split test into validation and test
    test_features = dataset['test_features']
    test_labels = dataset['test_labels']
    val_size = len(test_features) // 2
    
    val_features = test_features[:val_size]
    val_labels = test_labels[:val_size]
    test_features = test_features[val_size:]
    test_labels = test_labels[val_size:]
    
    print(f"Train: {len(dataset['train_features'])}, Val: {len(val_features)}, Test: {len(test_features)}")
    
    train_dataset = TensorDataset(dataset['train_features'], dataset['train_labels'])
    val_dataset = TensorDataset(val_features, val_labels)
    test_dataset = TensorDataset(test_features, test_labels)
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
    
    if args.use_ensemble:
        print("\n=== TRAINING ENSEMBLE OF MODELS ===")
        train_ensemble(train_loader, val_loader, test_loader, args, device, logger, models_dir)
    else:
        print(f"\n=== TRAINING SINGLE {args.model_type.upper()} MODEL ===")
        train_single_model(train_loader, val_loader, test_loader, args, device, logger, models_dir)
    
    print("\nTraining completed!")

def train_single_model(train_loader, val_loader, test_loader, args, device, logger, models_dir):
    """Train a single enhanced model."""
    
    # Create model
    n_mfcc = train_loader.dataset.tensors[0].shape[1]
    model = create_model(args.model_type, n_mfcc=n_mfcc).to(device)
    
    # Create advanced trainer
    trainer = AdvancedTrainer(model, device, loss_type=args.loss_type, use_curriculum=True)
    
    # Create optimizer and scheduler
    optimizer = create_advanced_optimizer(model, 'adamw', args.learning_rate, weight_decay=0.01)
    scheduler = create_lr_scheduler(optimizer, 'cosine', args.epochs)
    
    # Early stopping
    early_stopping = EarlyStopping(patience=20, min_delta=0.001, mode='min')
    
    # Training history
    train_losses, train_accuracies = [], []
    val_losses, val_accuracies = [], []
    
    best_val_acc = 0
    best_model_path = models_dir / f"best_{args.model_type}_{args.loss_type}.pth"
    
    print("Starting enhanced training...")
    
    for epoch in range(args.epochs):
        start_time = time.time()
        
        # Enhanced training epoch
        train_loss, train_acc = trainer.train_epoch_advanced(
            train_loader, optimizer, epoch, use_mixup=(epoch > 10)  # Start MixUp after warmup
        )
        
        # Validation with confidence metrics
        val_metrics = trainer.evaluate_with_confidence(val_loader)
        val_loss = val_metrics['accuracy']  # Use accuracy for validation
        val_acc = val_metrics['accuracy'] * 100
        
        # Update learning rate
        if scheduler:
            scheduler.step()
        
        # Save metrics
        train_losses.append(train_loss)
        train_accuracies.append(train_acc)
        val_losses.append(1.0 - val_loss)  # Convert accuracy to loss-like metric
        val_accuracies.append(val_acc)
        
        epoch_time = time.time() - start_time
        
        print(f'Epoch {epoch+1:3d}/{args.epochs} ({epoch_time:.1f}s) | '
              f'Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% | '
              f'Val Acc: {val_acc:.2f}%, Val F1: {val_metrics["f1"]:.4f}, '
              f'Confidence: {val_metrics["avg_confidence"]:.3f}')
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                'model_state_dict': model.state_dict(),
                'model_type': args.model_type,
                'epoch': epoch,
                'val_accuracy': val_acc,
                'val_metrics': val_metrics
            }, best_model_path)
            print(f"New best model saved! Val Accuracy: {val_acc:.2f}%")
        
        # Early stopping
        if early_stopping(1.0 - val_loss):
            print(f"Early stopping triggered at epoch {epoch+1}")
            break
    
    # Load best model for final evaluation
    print("\n=== FINAL EVALUATION ===")
    checkpoint = torch.load(best_model_path)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Final test evaluation
    final_metrics = trainer.evaluate_with_confidence(test_loader)
    
    print("=== FINAL TEST RESULTS ===")
    print(f"Accuracy: {final_metrics['accuracy']:.4f} ({final_metrics['accuracy']*100:.2f}%)")
    print(f"Precision: {final_metrics['precision']:.4f}")
    print(f"Recall: {final_metrics['recall']:.4f}")
    print(f"F1-Score: {final_metrics['f1']:.4f}")
    print(f"Average Confidence: {final_metrics['avg_confidence']:.3f}")
    print(f"Low Confidence Samples: {final_metrics['low_confidence_samples']}/{final_metrics['total_samples']}")
    
    # Calculate false positive rate
    fp_rate = (1 - final_metrics['precision']) if final_metrics['precision'] > 0 else 0
    print(f"False Positive Rate: {fp_rate:.4f} ({fp_rate*100:.2f}%)")
    
    # Save final model
    final_path = models_dir / f"enhanced_{args.model_type}_{args.loss_type}_final.pth"
    torch.save({
        'model_state_dict': model.state_dict(),
        'model_type': args.model_type,
        'loss_type': args.loss_type,
        'final_metrics': final_metrics,
        'training_args': vars(args)
    }, final_path)
    
    print(f"\nFinal model saved to: {final_path}")

def train_ensemble(train_loader, val_loader, test_loader, args, device, logger, models_dir):
    """Train ensemble of diverse models."""
    
    ensemble_trainer = ModelEnsembleTrainer()
    n_mfcc = train_loader.dataset.tensors[0].shape[1]
    
    # Train individual models
    model_types = ['standard', 'compact', 'attention']
    loss_types = ['focal', 'label_smooth', 'confidence']
    trained_models = []
    model_paths = []
    
    for i, (model_type, loss_type) in enumerate(zip(model_types, loss_types)):
        print(f"\n=== Training Model {i+1}/3: {model_type} with {loss_type} loss ===")
        
        # Create model
        model = create_model(model_type, n_mfcc=n_mfcc).to(device)
        trainer = AdvancedTrainer(model, device, loss_type=loss_type, use_curriculum=True)
        
        # Train model (reduced epochs for ensemble)
        optimizer = create_advanced_optimizer(model, 'adamw', args.learning_rate)
        
        best_val_acc = 0
        for epoch in range(args.epochs // 2):  # Fewer epochs per model
            train_loss, train_acc = trainer.train_epoch_advanced(train_loader, optimizer, epoch)
            val_metrics = trainer.evaluate_with_confidence(val_loader)
            
            if val_metrics['accuracy'] * 100 > best_val_acc:
                best_val_acc = val_metrics['accuracy'] * 100
                # Save individual model
                model_path = models_dir / f"ensemble_model_{i}_{model_type}_{loss_type}.pth"
                torch.save({
                    'model_state_dict': model.state_dict(),
                    'model_type': model_type,
                    'loss_type': loss_type,
                    'val_accuracy': best_val_acc
                }, model_path)
            
            if epoch % 10 == 0:
                print(f"  Epoch {epoch}: Val Acc {val_metrics['accuracy']*100:.2f}%")
        
        trained_models.append(model)
        model_paths.append(model_path)
        print(f"  Best validation accuracy: {best_val_acc:.2f}%")
    
    # Create ensemble
    print("\n=== Optimizing Ensemble Weights ===")
    best_weights = ensemble_trainer.optimize_weights(trained_models, val_loader, method='f1')
    
    # Create final ensemble
    ensemble = EnsembleModel(trained_models, best_weights)
    
    # Evaluate ensemble
    print("\n=== Final Ensemble Evaluation ===")
    ensemble.eval()
    all_predictions = []
    all_labels = []
    all_confidences = []
    
    with torch.no_grad():
        for features, labels in test_loader:
            features = features.to(device)
            
            # Get ensemble predictions with confidence
            predictions, probabilities, thresholds = ensemble.predict_with_confidence(
                features, base_threshold=0.45, confidence_boost=0.1  # Lower base threshold
            )
            
            max_probs = torch.max(probabilities, dim=1)[0]
            
            all_predictions.extend(predictions.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_confidences.extend(max_probs.cpu().numpy())
    
    # Calculate metrics
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
    
    accuracy = accuracy_score(all_labels, all_predictions)
    precision, recall, f1, _ = precision_recall_fscore_support(all_labels, all_predictions, average='binary')
    cm = confusion_matrix(all_labels, all_predictions)
    
    print("=== ENSEMBLE TEST RESULTS ===")
    print(f"Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-Score: {f1:.4f}")
    print(f"Average Confidence: {np.mean(all_confidences):.3f}")
    print(f"Confusion Matrix:\n{cm}")
    
    # Calculate error rates
    tn, fp, fn, tp = cm.ravel()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0
    
    print(f"\nError Analysis:")
    print(f"False Positive Rate: {fpr:.4f} ({fpr*100:.2f}%)")
    print(f"False Negative Rate: {fnr:.4f} ({fnr*100:.2f}%)")
    print(f"False Positives: {fp}, False Negatives: {fn}")
    
    # Save ensemble
    ensemble_path = models_dir / "enhanced_ensemble_final.pth"
    torch.save({
        'ensemble_state_dict': ensemble.state_dict(),
        'weights': best_weights,
        'model_paths': model_paths,
        'final_metrics': {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'fpr': fpr,
            'fnr': fnr,
            'confusion_matrix': cm.tolist()
        },
        'training_args': vars(args)
    }, ensemble_path)
    
    print(f"\nEnsemble saved to: {ensemble_path}")
    
    # Provide recommendations
    print("\n=== RECOMMENDATIONS ===")
    if accuracy > 0.92:
        print("✅ Excellent accuracy achieved! Model ready for deployment.")
    elif accuracy > 0.88:
        print("✅ Good accuracy. Consider fine-tuning or collecting more data.")
    else:
        print("⚠️  Accuracy below target. Collect more diverse training data.")
    
    if fpr < 0.05:
        print("✅ Low false positive rate - good for practical use.")
    else:
        print("⚠️  High false positive rate. Consider adjusting threshold or retraining.")

if __name__ == "__main__":
    main()