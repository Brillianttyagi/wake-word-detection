#!/usr/bin/env python3
"""
Advanced training utilities including focal loss, label smoothing,
and confidence-based training techniques for better accuracy.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional

class FocalLoss(nn.Module):
    """
    Focal Loss for addressing class imbalance.
    Focuses learning on hard, misclassified examples.
    """
    
    def __init__(self, alpha: float = 1.0, gamma: float = 2.0, reduction: str = 'mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

class LabelSmoothingCrossEntropy(nn.Module):
    """
    Label smoothing cross entropy loss.
    Prevents overconfident predictions and improves generalization.
    """
    
    def __init__(self, smoothing: float = 0.1):
        super(LabelSmoothingCrossEntropy, self).__init__()
        self.smoothing = smoothing
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        confidence = 1. - self.smoothing
        log_probs = F.log_softmax(inputs, dim=1)
        nll_loss = -log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        smooth_loss = -log_probs.mean(dim=1)
        loss = confidence * nll_loss + self.smoothing * smooth_loss
        return loss.mean()

class ConfidenceBasedLoss(nn.Module):
    """
    Confidence-based loss that penalizes uncertain predictions more heavily.
    """
    
    def __init__(self, confidence_penalty: float = 0.1):
        super(ConfidenceBasedLoss, self).__init__()
        self.confidence_penalty = confidence_penalty
        self.ce_loss = nn.CrossEntropyLoss(reduction='none')
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # Standard cross entropy
        ce = self.ce_loss(inputs, targets)
        
        # Calculate prediction confidence
        probs = F.softmax(inputs, dim=1)
        max_probs = torch.max(probs, dim=1)[0]
        
        # Penalize low-confidence predictions
        confidence_term = self.confidence_penalty * (1.0 - max_probs)
        
        # Total loss
        total_loss = ce + confidence_term
        return total_loss.mean()

class AdaptiveThreshold(nn.Module):
    """
    Adaptive threshold module that learns optimal thresholds during training.
    """
    
    def __init__(self, initial_threshold: float = 0.5):
        super(AdaptiveThreshold, self).__init__()
        self.threshold = nn.Parameter(torch.tensor(initial_threshold))
        self.temperature = nn.Parameter(torch.tensor(1.0))
    
    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        # Apply temperature scaling
        scaled_logits = logits / self.temperature
        probs = F.softmax(scaled_logits, dim=1)
        
        # Apply learned threshold
        predictions = (probs[:, 1] > torch.sigmoid(self.threshold)).float()
        return predictions, probs

class CurriculumLearning:
    """
    Curriculum learning strategy that gradually introduces harder samples.
    """
    
    def __init__(self, total_epochs: int, easy_ratio_start: float = 0.5, easy_ratio_end: float = 0.1):
        self.total_epochs = total_epochs
        self.easy_ratio_start = easy_ratio_start
        self.easy_ratio_end = easy_ratio_end
    
    def get_easy_ratio(self, current_epoch: int) -> float:
        """Get the ratio of easy samples to use in current epoch."""
        progress = current_epoch / self.total_epochs
        ratio = self.easy_ratio_start - (self.easy_ratio_start - self.easy_ratio_end) * progress
        return max(ratio, self.easy_ratio_end)
    
    def select_samples(self, features: torch.Tensor, labels: torch.Tensor, 
                      model: nn.Module, current_epoch: int) -> tuple:
        """Select samples based on difficulty (loss)."""
        model.eval()
        with torch.no_grad():
            outputs = model(features)
            losses = F.cross_entropy(outputs, labels, reduction='none')
        model.train()
        
        # Get easy ratio for current epoch
        easy_ratio = self.get_easy_ratio(current_epoch)
        n_easy = int(len(features) * easy_ratio)
        
        # Sort by loss (easy samples have lower loss)
        _, indices = torch.sort(losses)
        easy_indices = indices[:n_easy]
        hard_indices = indices[n_easy:]
        
        # Combine easy samples with some hard samples
        selected_indices = torch.cat([easy_indices, hard_indices[:len(hard_indices)//2]])
        
        return features[selected_indices], labels[selected_indices]

class MixUp:
    """
    MixUp data augmentation for improved generalization.
    """
    
    def __init__(self, alpha: float = 0.2):
        self.alpha = alpha
    
    def __call__(self, features: torch.Tensor, labels: torch.Tensor) -> tuple:
        batch_size = features.size(0)
        
        if self.alpha > 0:
            lam = np.random.beta(self.alpha, self.alpha)
        else:
            lam = 1
        
        # Random permutation
        index = torch.randperm(batch_size)
        
        # Mix features
        mixed_features = lam * features + (1 - lam) * features[index]
        
        # Mix labels
        labels_onehot = F.one_hot(labels, num_classes=2).float()
        mixed_labels = lam * labels_onehot + (1 - lam) * labels_onehot[index]
        
        return mixed_features, mixed_labels, lam

class AdvancedTrainer:
    """
    Enhanced trainer with advanced loss functions and training strategies.
    """
    
    def __init__(self, model: nn.Module, device: torch.device, 
                 loss_type: str = 'focal', use_curriculum: bool = True):
        self.model = model
        self.device = device
        self.use_curriculum = use_curriculum
        
        # Initialize loss function
        if loss_type == 'focal':
            self.criterion = FocalLoss(alpha=1.0, gamma=2.0)
        elif loss_type == 'label_smooth':
            self.criterion = LabelSmoothingCrossEntropy(smoothing=0.1)
        elif loss_type == 'confidence':
            self.criterion = ConfidenceBasedLoss(confidence_penalty=0.1)
        else:
            self.criterion = nn.CrossEntropyLoss()
        
        # Initialize curriculum learning
        if use_curriculum:
            self.curriculum = CurriculumLearning(total_epochs=100)
        
        # Initialize MixUp
        self.mixup = MixUp(alpha=0.2)
        
        # Adaptive threshold
        self.adaptive_threshold = AdaptiveThreshold().to(device)
        
        print(f"Using {loss_type} loss with curriculum learning: {use_curriculum}")
    
    def train_epoch_advanced(self, train_loader, optimizer, epoch: int, use_mixup: bool = True):
        """Advanced training epoch with curriculum learning and MixUp."""
        self.model.train()
        total_loss = 0
        correct = 0
        total = 0
        
        for batch_idx, (features, labels) in enumerate(train_loader):
            features, labels = features.to(self.device), labels.to(self.device)
            
            # Apply curriculum learning
            if self.use_curriculum and epoch > 5:  # Start curriculum after few epochs
                features, labels = self.curriculum.select_samples(features, labels, self.model, epoch)
            
            # Apply MixUp
            if use_mixup and np.random.random() > 0.5:
                mixed_features, mixed_labels, lam = self.mixup(features, labels)
                
                optimizer.zero_grad()
                outputs = self.model(mixed_features)
                
                # MixUp loss calculation
                loss = lam * self.criterion(outputs, labels) + (1 - lam) * self.criterion(outputs, labels)
                
            else:
                optimizer.zero_grad()
                outputs = self.model(features)
                loss = self.criterion(outputs, labels)
            
            loss.backward()
            
            # Gradient clipping for stability
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            # Statistics
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
        
        avg_loss = total_loss / len(train_loader)
        accuracy = 100. * correct / total
        
        return avg_loss, accuracy
    
    def evaluate_with_confidence(self, val_loader):
        """Evaluate model with confidence metrics."""
        self.model.eval()
        all_predictions = []
        all_labels = []
        all_confidences = []
        
        with torch.no_grad():
            for features, labels in val_loader:
                features = features.to(self.device)
                outputs = self.model(features)
                
                # Get predictions and confidences
                probs = F.softmax(outputs, dim=1)
                max_probs, predicted = torch.max(probs, dim=1)
                
                all_predictions.extend(predicted.cpu().numpy())
                all_labels.extend(labels.numpy())
                all_confidences.extend(max_probs.cpu().numpy())
        
        # Calculate metrics
        from sklearn.metrics import accuracy_score, precision_recall_fscore_support
        accuracy = accuracy_score(all_labels, all_predictions)
        precision, recall, f1, _ = precision_recall_fscore_support(all_labels, all_predictions, average='binary')
        
        # Confidence analysis
        avg_confidence = np.mean(all_confidences)
        low_confidence_samples = np.sum(np.array(all_confidences) < 0.7)
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'avg_confidence': avg_confidence,
            'low_confidence_samples': low_confidence_samples,
            'total_samples': len(all_labels)
        }

class EarlyStopping:
    """Enhanced early stopping with patience and minimum improvement."""
    
    def __init__(self, patience: int = 10, min_delta: float = 0.001, mode: str = 'min'):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False
    
    def __call__(self, val_score: float) -> bool:
        if self.best_score is None:
            self.best_score = val_score
        elif self._is_better(val_score):
            self.best_score = val_score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        
        return self.early_stop
    
    def _is_better(self, score: float) -> bool:
        if self.mode == 'min':
            return score < self.best_score - self.min_delta
        else:
            return score > self.best_score + self.min_delta

def create_advanced_optimizer(model: nn.Module, optimizer_type: str = 'adamw', 
                            learning_rate: float = 0.001, weight_decay: float = 0.01):
    """Create advanced optimizer with proper weight decay."""
    if optimizer_type == 'adamw':
        return torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    elif optimizer_type == 'sgd':
        return torch.optim.SGD(model.parameters(), lr=learning_rate, momentum=0.9, weight_decay=weight_decay)
    else:
        return torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

def create_lr_scheduler(optimizer, scheduler_type: str = 'cosine', epochs: int = 100):
    """Create learning rate scheduler."""
    if scheduler_type == 'cosine':
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    elif scheduler_type == 'step':
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.1)
    elif scheduler_type == 'plateau':
        return torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=10, factor=0.5)
    else:
        return None