#!/usr/bin/env python3
"""
train_effnet_cbam_adam.py

Clean, ready-to-run PyTorch training + evaluation script:
- EfficientNet-B0 backbone + CBAM attention
- Adam optimizer
- Automatic device selection (GPU if available else CPU)
- Checkpointing (best model saved)
- Training/validation loops + plots + confusion matrix + classification report
- Minimal required edits: dataset directories at top (defaults provided)

Requirements:
- torch, torchvision (torchvision with efficientnet_b0 available)
- numpy, matplotlib, seaborn, scikit-learn, pandas, tqdm, pillow
"""

import os
import json
import time
from datetime import datetime
from pathlib import Path
from typing import List, Tuple, Optional, Dict

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms, datasets, models
from PIL import Image
from tqdm import tqdm

# Visualization & metrics
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, precision_recall_fscore_support
import pandas as pd

# -------------------------
# User-editable configuration (minimal)
# -------------------------
TRAIN_DIR = "train_data"           # <--- update if needed
TEST_DIR = "test_data"             # <--- update if needed
BATCH_SIZE = 32
IMG_SIZE = (224, 224)
EPOCHS = 30
LEARNING_RATE = 1e-4
PATIENCE = 7                       # early stopping patience
CHECKPOINT_DIR = "checkpoints"
RESULTS_DIR = "results"
MODEL_SAVE_PATH = "efficientnet_cbam_adam_final.pth"
BEST_MODEL_PATH = "efficientnet_cbam_adam_best.pth"
NUM_WORKERS = 4
SEED = 42

# -------------------------
# Utility: device selection
# -------------------------
def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    else:
        print("⚠️  CUDA not available — falling back to CPU. Training will be slower.")
        return torch.device("cpu")

# -------------------------
# CBAM (PyTorch)
# -------------------------
class CBAMBlock(nn.Module):
    def __init__(self, channels: int, reduction: int = 16, kernel_size: int = 7):
        super().__init__()
        # Channel attention MLP implemented with conv layers (1x1)
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1, bias=False),
            nn.Sigmoid()
        )
        # Spatial attention: conv over concatenated avg/max
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        # Channel attention
        avg_pool = torch.mean(x, dim=(2, 3), keepdim=True)  # global avg
        ch_att = self.channel_attention(avg_pool)
        x = x * ch_att

        # Spatial attention
        avg_spatial = torch.mean(x, dim=1, keepdim=True)
        max_spatial, _ = torch.max(x, dim=1, keepdim=True)
        spatial_input = torch.cat([avg_spatial, max_spatial], dim=1)
        sp_att = self.spatial_attention(spatial_input)
        x = x * sp_att

        return x

# -------------------------
# EfficientNet-B0 + CBAM model
# -------------------------
class EfficientNetCBAM(nn.Module):
    def __init__(self, num_classes: int, pretrained: bool = True):
        super().__init__()
        # Use torchvision EfficientNet-B0
        # Note: requires torchvision version with models.efficientnet_b0 available
        eff = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
        self.features = eff.features  # convolutional feature extractor
        feature_channels = 1280  # EfficientNet-B0 final feature channels

        # Insert CBAM after features
        self.cbam = CBAMBlock(channels=feature_channels, reduction=16, kernel_size=7)

        # Pool + classifier head
        self.avgpool = eff.avgpool  # AdaptiveAvgPool2d((1,1))
        in_features = eff.classifier[1].in_features  # typically 1280
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.3, inplace=True),
            nn.Linear(in_features, num_classes)
        )

        # Initialize classifier weights if not pretrained
        if not pretrained:
            for m in self.classifier.modules():
                if isinstance(m, nn.Linear):
                    nn.init.kaiming_normal_(m.weight)

    def forward(self, x):
        x = self.features(x)
        x = self.cbam(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

# -------------------------
# Trainer (simplified, robust)
# -------------------------
class Trainer:
    def __init__(self,
                 model: nn.Module,
                 device: torch.device,
                 class_names: List[str],
                 checkpoint_dir: str = CHECKPOINT_DIR,
                 results_dir: str = RESULTS_DIR,
                 lr: float = LEARNING_RATE):
        self.model = model.to(device)
        self.device = device
        self.class_names = class_names
        self.checkpoint_dir = Path(checkpoint_dir)
        self.results_dir = Path(results_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.results_dir.mkdir(parents=True, exist_ok=True)

        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, mode='min', factor=0.5, patience=3, verbose=True)

        # history
        self.train_losses: List[float] = []
        self.val_losses: List[float] = []
        self.train_accs: List[float] = []
        self.val_accs: List[float] = []
        self.lrs: List[float] = []

        self.best_val_acc = 0.0
        self.epochs_no_improve = 0

    def train_epoch(self, dataloader: DataLoader) -> Tuple[float, float]:
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        pbar = tqdm(dataloader, desc="Train", leave=False)
        for images, labels in pbar:
            images = images.to(self.device)
            labels = labels.to(self.device)

            self.optimizer.zero_grad()
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            loss.backward()
            self.optimizer.step()

            running_loss += loss.item()
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

            pbar.set_postfix({'loss': f'{loss.item():.4f}', 'acc': f'{100.0 * correct / total:.2f}%'})

        epoch_loss = running_loss / len(dataloader)
        epoch_acc = 100.0 * correct / total if total else 0.0
        return epoch_loss, epoch_acc

    def validate(self, dataloader: DataLoader) -> Tuple[float, float]:
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        with torch.no_grad():
            pbar = tqdm(dataloader, desc="Val", leave=False)
            for images, labels in pbar:
                images = images.to(self.device)
                labels = labels.to(self.device)
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                running_loss += loss.item()
                _, preds = torch.max(outputs, 1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)
                pbar.set_postfix({'loss': f'{loss.item():.4f}', 'acc': f'{100.0 * correct / total:.2f}%'})

        avg_loss = running_loss / len(dataloader)
        accuracy = 100.0 * correct / total if total else 0.0
        return avg_loss, accuracy

    def save_best_model(self, path: str):
        torch.save(self.model.state_dict(), path)

    def save_checkpoint(self, epoch: int):
        ckpt = {
            'epoch': epoch,
            'model_state': self.model.state_dict(),
            'optimizer_state': self.optimizer.state_dict(),
            'scheduler_state': self.scheduler.state_dict(),
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'train_accs': self.train_accs,
            'val_accs': self.val_accs,
            'lrs': self.lrs,
            'best_val_acc': self.best_val_acc
        }
        torch.save(ckpt, str(self.checkpoint_dir / f'checkpoint_epoch_{epoch}.pth'))

    def fit(self,
            train_loader: DataLoader,
            val_loader: DataLoader,
            epochs: int = EPOCHS,
            patience: int = PATIENCE,
            best_model_path: str = BEST_MODEL_PATH):
        print(f"🚀 Starting training for {epochs} epochs")
        for epoch in range(1, epochs + 1):
            start = time.time()
            train_loss, train_acc = self.train_epoch(train_loader)
            val_loss, val_acc = self.validate(val_loader)

            # record history
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.train_accs.append(train_acc)
            self.val_accs.append(val_acc)
            self.lrs.append(self.optimizer.param_groups[0]['lr'])

            self.scheduler.step(val_loss)

            elapsed = time.time() - start
            print(f"Epoch {epoch:02d}/{epochs} — time: {elapsed:.1f}s  train_loss: {train_loss:.4f}  train_acc: {train_acc:.2f}%  val_loss: {val_loss:.4f}  val_acc: {val_acc:.2f}%  lr: {self.optimizer.param_groups[0]['lr']:.2e}")

            # check best
            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                self.epochs_no_improve = 0
                self.save_best_model(best_model_path)
                print(f"   💾 New best model saved: val_acc={val_acc:.2f}%")
            else:
                self.epochs_no_improve += 1

            # checkpoint every epoch
            self.save_checkpoint(epoch)

            # early stopping
            if self.epochs_no_improve >= patience:
                print(f"🛑 Early stopping after {epoch} epochs (no improvement for {patience} epochs).")
                break

        print("✅ Training finished")
        return {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'train_accs': self.train_accs,
            'val_accs': self.val_accs,
            'lrs': self.lrs,
            'best_val_acc': self.best_val_acc
        }

    # -------------------------
    # Reporting utilities
    # -------------------------
    def predict_all(self, dataloader: DataLoader) -> Tuple[List[int], List[int]]:
        self.model.eval()
        preds = []
        targets = []
        with torch.no_grad():
            for images, labels in tqdm(dataloader, desc="Predict"):
                images = images.to(self.device)
                outputs = self.model(images)
                _, predicted = torch.max(outputs, 1)
                preds.extend(predicted.cpu().numpy().tolist())
                targets.extend(labels.numpy().tolist())
        return preds, targets

    def plot_training_curves(self, save_path: Optional[str] = None):
        epochs = range(1, len(self.train_losses) + 1)
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Accuracy
        axes[0].plot(epochs, self.train_accs, label='Train Acc', linewidth=2)
        axes[0].plot(epochs, self.val_accs, label='Val Acc', linewidth=2)
        axes[0].set_title('Accuracy')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Accuracy (%)')
        axes[0].legend()
        axes[0].grid(True)

        # Loss
        axes[1].plot(epochs, self.train_losses, label='Train Loss', linewidth=2)
        axes[1].plot(epochs, self.val_losses, label='Val Loss', linewidth=2)
        axes[1].set_title('Loss')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Loss')
        axes[1].legend()
        axes[1].grid(True)

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()

    def plot_confusion_matrix(self, preds: List[int], targets: List[int], save_path: Optional[str] = None):
        cm = confusion_matrix(targets, preds)
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=self.class_names, yticklabels=self.class_names)
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.title('Confusion Matrix')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        return cm

    def save_classification_report(self, preds: List[int], targets: List[int], save_path: Optional[str] = None) -> pd.DataFrame:
        report_dict = classification_report(targets, preds, target_names=self.class_names, output_dict=True, zero_division=0)
        report_df = pd.DataFrame(report_dict).transpose()
        if save_path:
            # save image and csv
            fig, ax = plt.subplots(figsize=(10, max(6, len(self.class_names)*0.3)))
            ax.axis('off')
            ax.table(cellText=report_df.round(4).values,
                     rowLabels=report_df.index,
                     colLabels=report_df.columns,
                     cellLoc='center',
                     loc='center')
            plt.title('Classification Report', pad=20)
            plt.tight_layout()
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            report_df.to_csv(save_path.replace('.png', '.csv'))
        return report_df

# -------------------------
# Predictor wrapper (simple)
# -------------------------
class Predictor:
    def __init__(self, model: nn.Module, class_names: List[str], device: torch.device):
        self.model = model.to(device)
        self.class_names = class_names
        self.device = device
        self.transform = transforms.Compose([
            transforms.Resize(IMG_SIZE),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225])
        ])

    def predict(self, image_path: str, topk: int = 3) -> Dict:
        self.model.eval()
        try:
            img = Image.open(image_path).convert('RGB')
            x = self.transform(img).unsqueeze(0).to(self.device)
            with torch.no_grad():
                outputs = self.model(x)
                probs = torch.softmax(outputs, dim=1).cpu().numpy()[0]
            top_idxs = np.argsort(probs)[-topk:][::-1]
            top = [{'class': self.class_names[i], 'confidence': float(probs[i])} for i in top_idxs]
            return {'predictions': top}
        except Exception as e:
            return {'error': str(e)}

# -------------------------
# Main
# -------------------------
def main():
    torch.manual_seed(SEED)
    device = get_device()
    print(f"Using device: {device}")

    # Data transforms
    train_transform = transforms.Compose([
        transforms.Resize(IMG_SIZE),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])
    val_transform = transforms.Compose([
        transforms.Resize(IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])

    # Load datasets
    if not os.path.isdir(TRAIN_DIR) or not os.path.isdir(TEST_DIR):
        raise FileNotFoundError(f"Train or test directory not found. Expected TRAIN_DIR={TRAIN_DIR}, TEST_DIR={TEST_DIR}")

    train_dataset = datasets.ImageFolder(TRAIN_DIR, transform=train_transform)
    test_dataset = datasets.ImageFolder(TEST_DIR, transform=val_transform)
    class_names = train_dataset.classes
    num_classes = len(class_names)
    print(f"Loaded datasets: {len(train_dataset)} train images, {len(test_dataset)} test images. Classes: {num_classes}")

    # Split train -> train/val
    train_size = int(0.8 * len(train_dataset))
    val_size = len(train_dataset) - train_size
    train_subset, val_subset = torch.utils.data.random_split(train_dataset, [train_size, val_size])

    train_loader = DataLoader(train_subset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)
    val_loader = DataLoader(val_subset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

    # Build model
    model = EfficientNetCBAM(num_classes=num_classes, pretrained=True)
    print(f"Model built. Trainable params: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    # Trainer
    trainer = Trainer(model=model, device=device, class_names=class_names, checkpoint_dir=CHECKPOINT_DIR, results_dir=RESULTS_DIR, lr=LEARNING_RATE)

    # Fit
    history = trainer.fit(train_loader=train_loader, val_loader=val_loader, epochs=EPOCHS, patience=PATIENCE, best_model_path=BEST_MODEL_PATH)

    # Save final model (full state)
    torch.save(model.state_dict(), MODEL_SAVE_PATH)
    print(f"Final model saved to: {MODEL_SAVE_PATH}")
    print(f"Best model saved to: {BEST_MODEL_PATH}")

    # Generate evaluation reports on test set
    preds, targets = trainer.predict_all(test_loader)
    # confusion matrix
    cm_path = os.path.join(RESULTS_DIR, "confusion_matrix.png")
    trainer.plot_confusion_matrix(preds, targets, save_path=cm_path)
    # classification report
    report_path = os.path.join(RESULTS_DIR, "classification_report.png")
    report_df = trainer.save_classification_report(preds, targets, save_path=report_path)
    # training curves
    curves_path = os.path.join(RESULTS_DIR, "training_curves.png")
    trainer.plot_training_curves(save_path=curves_path)

    # Optionally: print CSV of metrics
    csv_metrics = os.path.join(RESULTS_DIR, "classification_report.csv")
    report_df.to_csv(csv_metrics)
    print(f"Reports saved in: {RESULTS_DIR}")

    # Example predictor usage
    predictor = Predictor(model, class_names, device)
    print("\nExample prediction on a sample of test images:")
    sample_paths = [test_dataset.samples[i][0] for i in np.random.choice(len(test_dataset), size=min(3, len(test_dataset)), replace=False)]
    for p in sample_paths:
        print(p, "->", predictor.predict(p))

if __name__ == "__main__":
    main()
