#!/usr/bin/env python3
"""
Training script for the keyword detection CNN model.
"""

import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
)
import time

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from utils.audio_preprocessing import create_dataset
from utils.model import create_model
from utils.logger import get_logger


class KeywordTrainer:
    def __init__(self, model_type="standard", learning_rate=0.001, batch_size=32):
        self.model_type = model_type
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")

        # Initialize logging
        self.logger = get_logger()

        # Log training configuration
        config = {
            "model_type": model_type,
            "learning_rate": learning_rate,
            "batch_size": batch_size,
            "device": str(self.device),
        }
        self.logger.log_training_start(config)

        # Initialize model
        self.model = None
        self.optimizer = None
        self.criterion = nn.CrossEntropyLoss()

        # Training history
        self.train_losses = []
        self.train_accuracies = []
        self.val_losses = []
        self.val_accuracies = []

    def prepare_data(self, data_dir, test_split=0.2, val_split=0.1):
        """Prepare training, validation, and test datasets."""
        print("Preparing datasets...")
        dataset = create_dataset(
            Path(data_dir), test_split=test_split + val_split, augment=True
        )

        # Extract data
        train_features = dataset["train_features"]
        train_labels = dataset["train_labels"]
        test_features = dataset["test_features"]  # This includes val + test
        test_labels = dataset["test_labels"]

        # Split test set into validation and test
        val_size = int(len(test_features) * (val_split / (test_split + val_split)))

        val_features = test_features[:val_size]
        val_labels = test_labels[:val_size]
        test_features = test_features[val_size:]
        test_labels = test_labels[val_size:]

        print(f"Train samples: {len(train_features)}")
        print(f"Validation samples: {len(val_features)}")
        print(f"Test samples: {len(test_features)}")

        # Log dataset information
        self.logger.app_logger.info(
            f"Dataset prepared - Train: {len(train_features)}, Val: {len(val_features)}, Test: {len(test_features)}"
        )

        # Calculate and log class balance
        train_positive = torch.sum(train_labels).item()
        train_negative = len(train_labels) - train_positive
        balance_ratio = (
            train_negative / train_positive if train_positive > 0 else float("inf")
        )

        self.logger.app_logger.info(
            f"Class balance - Positive: {train_positive}, Negative: {train_negative}, Ratio: {balance_ratio:.2f}:1"
        )

        if balance_ratio > 2.0:
            self.logger.app_logger.warning(
                f"Dataset imbalanced! Ratio: {balance_ratio:.1f}:1 - consider rebalancing"
            )

        # Create data loaders
        train_dataset = TensorDataset(train_features, train_labels)
        val_dataset = TensorDataset(val_features, val_labels)
        test_dataset = TensorDataset(test_features, test_labels)

        self.train_loader = DataLoader(
            train_dataset, batch_size=self.batch_size, shuffle=True
        )
        self.val_loader = DataLoader(
            val_dataset, batch_size=self.batch_size, shuffle=False
        )
        self.test_loader = DataLoader(
            test_dataset, batch_size=self.batch_size, shuffle=False
        )

        # Initialize model based on input shape
        n_mfcc = train_features.shape[1]
        self.model = create_model(self.model_type, n_mfcc=n_mfcc).to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate)

        return dataset["preprocessor"]

    def train_epoch(self):
        """Train for one epoch."""
        self.model.train()
        total_loss = 0
        correct = 0
        total = 0

        for batch_features, batch_labels in self.train_loader:
            batch_features = batch_features.to(self.device)
            batch_labels = batch_labels.to(self.device)

            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(batch_features)
            loss = self.criterion(outputs, batch_labels)

            # Backward pass
            loss.backward()
            self.optimizer.step()

            # Statistics
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += batch_labels.size(0)
            correct += predicted.eq(batch_labels).sum().item()

        avg_loss = total_loss / len(self.train_loader)
        accuracy = 100.0 * correct / total

        return avg_loss, accuracy

    def validate(self):
        """Validate the model."""
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0

        with torch.no_grad():
            for batch_features, batch_labels in self.val_loader:
                batch_features = batch_features.to(self.device)
                batch_labels = batch_labels.to(self.device)

                outputs = self.model(batch_features)
                loss = self.criterion(outputs, batch_labels)

                total_loss += loss.item()
                _, predicted = outputs.max(1)
                total += batch_labels.size(0)
                correct += predicted.eq(batch_labels).sum().item()

        avg_loss = total_loss / len(self.val_loader)
        accuracy = 100.0 * correct / total

        return avg_loss, accuracy

    def train(self, epochs=50, patience=10):
        """Train the model with early stopping."""
        print(f"Starting training for {epochs} epochs...")
        best_val_loss = float("inf")
        patience_counter = 0

        for epoch in range(epochs):
            start_time = time.time()

            # Train
            train_loss, train_acc = self.train_epoch()

            # Validate
            val_loss, val_acc = self.validate()

            # Save metrics
            self.train_losses.append(train_loss)
            self.train_accuracies.append(train_acc)
            self.val_losses.append(val_loss)
            self.val_accuracies.append(val_acc)

            epoch_time = time.time() - start_time

            print(
                f"Epoch {epoch+1:3d}/{epochs} ({epoch_time:.1f}s) | "
                f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% | "
                f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%"
            )

            # Log epoch results
            self.logger.log_training_epoch(
                epoch + 1, train_loss, train_acc, val_loss, val_acc, epoch_time
            )

            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                # Save best model
                self.save_model("best_model.pth")
            else:
                patience_counter += 1

            if patience_counter >= patience:
                print(f"Early stopping triggered after {epoch+1} epochs")
                break

        print("Training completed!")

        # Log training completion
        final_metrics = {
            "total_epochs": len(self.train_losses),
            "best_val_accuracy": max(self.val_accuracies) if self.val_accuracies else 0,
            "final_train_loss": self.train_losses[-1] if self.train_losses else 0,
            "final_val_loss": self.val_losses[-1] if self.val_losses else 0,
            "final_train_accuracy": (
                self.train_accuracies[-1] if self.train_accuracies else 0
            ),
            "final_val_accuracy": self.val_accuracies[-1] if self.val_accuracies else 0,
        }

        # Store final metrics for logging
        self.final_metrics = final_metrics

    def evaluate_test_set(self):
        """Evaluate model on test set."""
        self.model.eval()
        all_predictions = []
        all_labels = []

        with torch.no_grad():
            for batch_features, batch_labels in self.test_loader:
                batch_features = batch_features.to(self.device)
                outputs = self.model(batch_features)
                _, predicted = outputs.max(1)

                all_predictions.extend(predicted.cpu().numpy())
                all_labels.extend(batch_labels.numpy())

        # Calculate metrics
        accuracy = accuracy_score(all_labels, all_predictions)
        precision, recall, f1, _ = precision_recall_fscore_support(
            all_labels, all_predictions, average="binary"
        )
        cm = confusion_matrix(all_labels, all_predictions)

        print("\n=== TEST SET EVALUATION ===")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1-Score: {f1:.4f}")
        print(f"Confusion Matrix:\n{cm}")

        # Label meanings: 0=other, 1=aipoc
        tn, fp, fn, tp = cm.ravel()
        print(f"\nDetailed Results:")
        print(f"True Negatives (correct 'other'): {tn}")
        print(f"False Positives (false 'aipoc'): {fp}")
        print(f"False Negatives (missed 'aipoc'): {fn}")
        print(f"True Positives (correct 'aipoc'): {tp}")

        # Log test results
        test_results = {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "confusion_matrix": cm.tolist(),
            "true_negatives": int(tn),
            "false_positives": int(fp),
            "false_negatives": int(fn),
            "true_positives": int(tp),
        }

        self.logger.train_logger.info(f"Test evaluation completed: {test_results}")

        return test_results

    def plot_training_history(self, save_path=None):
        """Plot training history."""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

        # Loss plot
        ax1.plot(self.train_losses, label="Train Loss")
        ax1.plot(self.val_losses, label="Validation Loss")
        ax1.set_title("Model Loss")
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Loss")
        ax1.legend()

        # Accuracy plot
        ax2.plot(self.train_accuracies, label="Train Accuracy")
        ax2.plot(self.val_accuracies, label="Validation Accuracy")
        ax2.set_title("Model Accuracy")
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("Accuracy (%)")
        ax2.legend()

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path)
            print(f"Training history saved to {save_path}")

        plt.show()

    def save_model(self, filename, models_dir=None):
        """Save the trained model."""
        if models_dir is None:
            models_dir = Path(__file__).parent.parent / "models"
        else:
            models_dir = Path(models_dir)

        models_dir.mkdir(exist_ok=True)
        filepath = models_dir / filename

        torch.save(
            {
                "model_state_dict": self.model.state_dict(),
                "model_type": self.model_type,
                "train_losses": self.train_losses,
                "train_accuracies": self.train_accuracies,
                "val_losses": self.val_losses,
                "val_accuracies": self.val_accuracies,
            },
            filepath,
        )

        print(f"Model saved to {filepath}")

        # Log training completion
        if hasattr(self, "final_metrics"):
            self.logger.log_training_complete(self.final_metrics, filepath)
        else:
            # Create final metrics from current state
            final_metrics = {
                "total_epochs": len(self.train_losses),
                "best_val_accuracy": (
                    max(self.val_accuracies) if self.val_accuracies else 0
                ),
                "final_train_loss": self.train_losses[-1] if self.train_losses else 0,
                "final_val_loss": self.val_losses[-1] if self.val_losses else 0,
            }
            self.logger.log_training_complete(final_metrics, filepath)


def main():
    # Configuration
    DATA_DIR = Path(__file__).parent.parent / "data"

    if not (DATA_DIR / "aipoc").exists() or not (DATA_DIR / "other").exists():
        print("Error: Training data not found!")
        print(
            "Please run 'python scripts/collect_data.py' first to collect training samples."
        )
        return

    print("=== KEYWORD DETECTION MODEL TRAINING ===")

    # Choose model type
    model_choice = input(
        "Choose model type (1=standard, 2=compact, 3=attention): "
    ).strip()
    if model_choice == "2":
        model_type = "compact"
    elif model_choice == "3":
        model_type = "attention"
    else:
        model_type = "standard"

    # Initialize trainer
    trainer = KeywordTrainer(model_type=model_type)

    # Prepare data
    preprocessor = trainer.prepare_data(DATA_DIR)

    # Train model
    trainer.train(epochs=100, patience=15)

    # Evaluate
    test_results = trainer.evaluate_test_set()

    # Plot training history
    trainer.plot_training_history(
        save_path=Path(__file__).parent.parent / "models" / "training_history.png"
    )

    # Save final model and preprocessor
    trainer.save_model("final_model.pth")

    # Save preprocessor settings
    import pickle

    preprocessor_path = Path(__file__).parent.parent / "models" / "preprocessor.pkl"
    with open(preprocessor_path, "wb") as f:
        pickle.dump(preprocessor, f)
    print(f"Preprocessor saved to {preprocessor_path}")

    print("\nTraining complete! Models saved in the 'models' directory.")


if __name__ == "__main__":
    main()
