#!/usr/bin/env python3
"""
Ensemble methods for improved keyword detection accuracy.
Combines multiple models for better predictions and reduced false positives.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from pathlib import Path
from typing import List, Dict, Any
import pickle

from .model import create_model

class EnsembleModel(nn.Module):
    """
    Ensemble of multiple keyword detection models.
    Uses voting and weighted averaging for predictions.
    """
    
    def __init__(self, models: List[nn.Module], weights: List[float] = None):
        super(EnsembleModel, self).__init__()
        self.models = nn.ModuleList(models)
        self.n_models = len(models)
        
        if weights is None:
            self.weights = [1.0 / self.n_models] * self.n_models
        else:
            assert len(weights) == self.n_models, "Number of weights must match number of models"
            self.weights = weights
    
    def forward(self, x):
        """Forward pass through all models and combine outputs."""
        outputs = []
        for model in self.models:
            with torch.no_grad():
                output = model(x)
                outputs.append(output)
        
        # Stack outputs and apply weights
        stacked_outputs = torch.stack(outputs, dim=0)  # (n_models, batch_size, n_classes)
        weights_tensor = torch.tensor(self.weights, device=x.device).view(-1, 1, 1)
        
        # Weighted average
        weighted_output = torch.sum(stacked_outputs * weights_tensor, dim=0)
        return weighted_output
    
    def predict_proba(self, x, use_temperature=True):
        """Return ensemble prediction probabilities."""
        with torch.no_grad():
            logits = self.forward(x)
            
            if use_temperature:
                # Apply temperature scaling for better calibration
                temperature = 1.3
                probabilities = F.softmax(logits / temperature, dim=1)
            else:
                probabilities = F.softmax(logits, dim=1)
                
            return probabilities
    
    def predict_with_confidence(self, x, base_threshold=0.5, confidence_boost=0.1):
        """
        Advanced prediction with confidence-based thresholding.
        
        Args:
            x: Input features
            base_threshold: Base threshold for classification
            confidence_boost: Boost factor for high-confidence predictions
        """
        probabilities = self.predict_proba(x)
        
        # Calculate ensemble agreement (confidence measure)
        individual_probs = []
        for model in self.models:
            with torch.no_grad():
                logits = model(x)
                probs = F.softmax(logits, dim=1)
                individual_probs.append(probs)
        
        individual_probs = torch.stack(individual_probs, dim=0)
        
        # Calculate standard deviation across models (disagreement measure)
        prob_std = torch.std(individual_probs[:, :, 1], dim=0)  # Std of positive class
        
        # Higher std = more disagreement = lower confidence
        confidence_penalty = prob_std * 0.3
        
        # Dynamic threshold based on model agreement
        dynamic_threshold = base_threshold + confidence_penalty
        
        # Apply confidence boost for very confident predictions
        max_prob = torch.max(probabilities, dim=1)[0]
        high_confidence_mask = max_prob > 0.8
        dynamic_threshold = torch.where(
            high_confidence_mask,
            dynamic_threshold - confidence_boost,
            dynamic_threshold
        )
        
        predictions = (probabilities[:, 1] > dynamic_threshold).long()
        
        return predictions, probabilities, dynamic_threshold

class ModelEnsembleTrainer:
    """Train and manage ensemble of models with different configurations."""
    
    def __init__(self):
        self.models = []
        self.model_configs = []
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    def create_diverse_models(self, n_mfcc=13) -> List[nn.Module]:
        """Create diverse models for ensemble."""
        models = []
        configs = []
        
        # Model 1: Standard CNN
        model1 = create_model('standard', n_mfcc=n_mfcc)
        models.append(model1)
        configs.append({'type': 'standard', 'name': 'StandardCNN'})
        
        # Model 2: Compact CNN
        model2 = create_model('compact', n_mfcc=n_mfcc)
        models.append(model2)
        configs.append({'type': 'compact', 'name': 'CompactCNN'})
        
        # Model 3: Attention CNN
        model3 = create_model('attention', n_mfcc=n_mfcc)
        models.append(model3)
        configs.append({'type': 'attention', 'name': 'AttentionCNN'})
        
        self.models = [m.to(self.device) for m in models]
        self.model_configs = configs
        
        return self.models
    
    def load_trained_models(self, model_paths: List[Path]) -> List[nn.Module]:
        """Load pre-trained models from saved checkpoints."""
        models = []
        
        for path in model_paths:
            if not path.exists():
                print(f"Warning: Model file {path} not found, skipping...")
                continue
                
            checkpoint = torch.load(path, map_location=self.device)
            model_type = checkpoint.get('model_type', 'standard')
            
            # Extract n_mfcc from state dict if available
            n_mfcc = 13  # default
            if 'conv1.weight' in checkpoint['model_state_dict']:
                # Try to infer n_mfcc from model architecture
                pass
            
            model = create_model(model_type, n_mfcc=n_mfcc)
            model.load_state_dict(checkpoint['model_state_dict'])
            model.to(self.device)
            model.eval()
            
            models.append(model)
            print(f"Loaded {model_type} model from {path}")
        
        return models
    
    def optimize_weights(self, models: List[nn.Module], val_loader, method='accuracy'):
        """
        Optimize ensemble weights based on validation performance.
        
        Args:
            models: List of trained models
            val_loader: Validation data loader
            method: 'accuracy', 'f1', or 'loss'
        """
        n_models = len(models)
        best_weights = None
        best_score = 0 if method in ['accuracy', 'f1'] else float('inf')
        
        # Grid search over possible weights
        from itertools import product
        weight_options = [0.1, 0.2, 0.3, 0.4, 0.5]
        
        print(f"Optimizing ensemble weights using {method}...")
        
        for weights in product(weight_options, repeat=n_models):
            # Normalize weights
            total_weight = sum(weights)
            if total_weight == 0:
                continue
            normalized_weights = [w / total_weight for w in weights]
            
            # Create ensemble with these weights
            ensemble = EnsembleModel(models, normalized_weights)
            ensemble.eval()
            
            # Evaluate on validation set
            score = self._evaluate_ensemble(ensemble, val_loader, method)
            
            is_better = (score > best_score) if method in ['accuracy', 'f1'] else (score < best_score)
            
            if is_better:
                best_score = score
                best_weights = normalized_weights
                
        print(f"Best ensemble weights: {best_weights}")
        print(f"Best {method} score: {best_score:.4f}")
        
        return best_weights
    
    def _evaluate_ensemble(self, ensemble: EnsembleModel, val_loader, metric='accuracy'):
        """Evaluate ensemble on validation set."""
        all_predictions = []
        all_labels = []
        total_loss = 0
        criterion = nn.CrossEntropyLoss()
        
        with torch.no_grad():
            for batch_features, batch_labels in val_loader:
                batch_features = batch_features.to(self.device)
                batch_labels = batch_labels.to(self.device)
                
                outputs = ensemble(batch_features)
                loss = criterion(outputs, batch_labels)
                total_loss += loss.item()
                
                _, predicted = outputs.max(1)
                all_predictions.extend(predicted.cpu().numpy())
                all_labels.extend(batch_labels.cpu().numpy())
        
        if metric == 'accuracy':
            from sklearn.metrics import accuracy_score
            return accuracy_score(all_labels, all_predictions)
        elif metric == 'f1':
            from sklearn.metrics import f1_score
            return f1_score(all_labels, all_predictions)
        elif metric == 'loss':
            return total_loss / len(val_loader)
        
        return 0

def create_ensemble_from_models(model_paths: List[Path], weights: List[float] = None) -> EnsembleModel:
    """Create ensemble from saved model files."""
    trainer = ModelEnsembleTrainer()
    models = trainer.load_trained_models(model_paths)
    
    if not models:
        raise ValueError("No valid models found to create ensemble")
    
    return EnsembleModel(models, weights)

def save_ensemble(ensemble: EnsembleModel, save_path: Path, metadata: Dict[str, Any] = None):
    """Save ensemble model with metadata."""
    save_data = {
        'model_state_dict': ensemble.state_dict(),
        'weights': ensemble.weights,
        'n_models': ensemble.n_models,
        'metadata': metadata or {}
    }
    
    torch.save(save_data, save_path)
    print(f"Ensemble saved to {save_path}")

def load_ensemble(model_paths: List[Path], ensemble_path: Path = None) -> EnsembleModel:
    """Load ensemble model."""
    if ensemble_path and ensemble_path.exists():
        # Load pre-saved ensemble
        data = torch.load(ensemble_path)
        # This requires the individual models to be loaded first
        models = ModelEnsembleTrainer().load_trained_models(model_paths)
        ensemble = EnsembleModel(models, data['weights'])
        return ensemble
    else:
        # Create new ensemble from model paths
        return create_ensemble_from_models(model_paths)