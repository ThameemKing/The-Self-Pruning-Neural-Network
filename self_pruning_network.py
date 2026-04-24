"""
Self-Pruning Neural Network Implementation
==========================================

This script implements a neural network that learns to prune itself during training
by associating learnable "gate" parameters with each weight. The network uses a
custom PrunableLinear layer and sparsity regularization to encourage sparse connections.

Task: CIFAR-10 Image Classification with Automatic Weight Pruning
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import json
import os


# ============================================================================
# Part 1: PrunableLinear Layer Implementation
# ============================================================================

class PrunableLinear(nn.Module):
    """
    A custom Linear layer with learnable gate parameters for self-pruning.
    
    Each weight is multiplied by a gate value (sigmoid(gate_scores)) during the
    forward pass. This allows the network to learn which weights are important
    and which can be pruned (gate -> 0).
    
    Args:
        in_features (int): Size of input features
        out_features (int): Size of output features
        bias (bool): Whether to use bias. Default: True
    """
    
    def __init__(self, in_features, out_features, bias=True):
        super(PrunableLinear, self).__init__()
        
        # Standard linear layer parameters
        self.weight = nn.Parameter(torch.Tensor(out_features, in_features))
        self.bias = nn.Parameter(torch.Tensor(out_features)) if bias else None
        
        # Gate parameters - one gate per weight
        # These are learned parameters that control which weights are active
        self.gate_scores = nn.Parameter(torch.Tensor(out_features, in_features))
        
        self.in_features = in_features
        self.out_features = out_features
        
        # Initialize parameters
        self._init_parameters()
    
    def _init_parameters(self):
        """Initialize weights and gates with appropriate distributions."""
        # Initialize weights using Kaiming uniform distribution
        nn.init.kaiming_uniform_(self.weight, a=np.sqrt(5))
        
        # Initialize gates to high values (sigmoid(high_value) ≈ 1)
        # This starts with all weights active and gradually prunes them
        nn.init.constant_(self.gate_scores, 1.0)
        
        # Initialize bias
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / np.sqrt(fan_in)
            nn.init.uniform_(self.bias, -bound, bound)
    
    def forward(self, x):
        """
        Forward pass with gated weight multiplication.
        
        Process:
        1. Convert gate_scores to gate values using sigmoid (output in [0, 1])
        2. Element-wise multiply weights by gates to get pruned weights
        3. Perform standard linear transformation using pruned weights
        
        Args:
            x: Input tensor of shape (batch_size, in_features)
            
        Returns:
            Output tensor of shape (batch_size, out_features)
        """
        # Apply sigmoid to gate_scores to get gates in [0, 1]
        # sigmoid(x) = 1 / (1 + exp(-x))
        gates = torch.sigmoid(self.gate_scores)
        
        # Compute pruned weights: element-wise multiplication
        # If gate is 0, the weight is effectively removed
        pruned_weights = self.weight * gates
        
        # Standard linear transformation: y = x @ W^T + b
        output = torch.nn.functional.linear(x, pruned_weights, self.bias)
        
        return output
    
    def get_gates(self):
        """Return the current gate values (sigmoid applied to gate_scores)."""
        return torch.sigmoid(self.gate_scores)
    
    def get_sparsity(self, threshold=1e-2):
        """
        Calculate the sparsity level of this layer.
        
        Sparsity = percentage of weights with gate value < threshold
        
        Args:
            threshold (float): Gate value below which a weight is considered pruned
            
        Returns:
            float: Sparsity percentage (0-100)
        """
        gates = self.get_gates()
        num_pruned = (gates < threshold).sum().item()
        total = gates.numel()
        return (num_pruned / total) * 100


# ============================================================================
# Part 2: Self-Pruning Neural Network Architecture
# ============================================================================

class PrunableNet(nn.Module):
    """
    A feed-forward neural network using PrunableLinear layers for CIFAR-10 classification.
    
    Architecture:
    - Input: 32x32 RGB images (3072 flattened features)
    - Hidden layer 1: 3072 -> 512 (ReLU)
    - Hidden layer 2: 512 -> 256 (ReLU)
    - Hidden layer 3: 256 -> 128 (ReLU)
    - Output layer: 128 -> 10 (logits for 10 classes)
    """
    
    def __init__(self):
        super(PrunableNet, self).__init__()
        
        # Prunable linear layers
        self.fc1 = PrunableLinear(3 * 32 * 32, 512)  # CIFAR-10: 3 channels, 32x32
        self.relu1 = nn.ReLU()
        
        self.fc2 = PrunableLinear(512, 256)
        self.relu2 = nn.ReLU()
        
        self.fc3 = PrunableLinear(256, 128)
        self.relu3 = nn.ReLU()
        
        self.fc4 = PrunableLinear(128, 10)  # 10 classes for CIFAR-10
    
    def forward(self, x):
        """
        Forward pass through the network.
        
        Args:
            x: Input tensor of shape (batch_size, 3, 32, 32)
            
        Returns:
            Output logits of shape (batch_size, 10)
        """
        # Flatten the image
        x = x.view(x.size(0), -1)
        
        # Pass through prunable layers
        x = self.fc1(x)
        x = self.relu1(x)
        
        x = self.fc2(x)
        x = self.relu2(x)
        
        x = self.fc3(x)
        x = self.relu3(x)
        
        x = self.fc4(x)
        
        return x
    
    def get_total_sparsity(self, threshold=1e-2):
        """
        Calculate overall network sparsity across all prunable layers.
        
        Args:
            threshold (float): Gate value threshold for pruning
            
        Returns:
            float: Overall sparsity percentage
        """
        total_pruned = 0
        total_weights = 0
        
        for module in self.modules():
            if isinstance(module, PrunableLinear):
                gates = module.get_gates()
                total_pruned += (gates < threshold).sum().item()
                total_weights += gates.numel()
        
        return (total_pruned / total_weights) * 100 if total_weights > 0 else 0
    
    def get_all_gates(self):
        """Return all gate values from the network."""
        all_gates = []
        for module in self.modules():
            if isinstance(module, PrunableLinear):
                gates = module.get_gates()
                all_gates.append(gates.detach().cpu().flatten())
        return torch.cat(all_gates) if all_gates else torch.tensor([])


# ============================================================================
# Part 3: Training Loop with Sparsity Regularization
# ============================================================================

def calculate_sparsity_loss(model):
    """
    Calculate the L1-norm sparsity loss for all gates in the network.
    
    Sparsity Loss = sum of all gate values
    
    This encourages gates to become zero through gradient descent.
    The L1 norm is known to induce sparsity in optimization problems.
    
    Args:
        model: PrunableNet instance
        
    Returns:
        torch.Tensor: Scalar sparsity loss
    """
    sparsity_loss = 0
    for module in model.modules():
        if isinstance(module, PrunableLinear):
            gates = torch.sigmoid(module.gate_scores)
            sparsity_loss = sparsity_loss + gates.sum()
    
    return sparsity_loss


def train_epoch(model, train_loader, criterion, optimizer, sparsity_lambda, device):
    """
    Train the model for one epoch.
    
    Args:
        model: PrunableNet instance
        train_loader: DataLoader for training data
        criterion: Classification loss function (CrossEntropyLoss)
        optimizer: Optimizer for weight updates
        sparsity_lambda: Weight of sparsity loss term
        device: Device to run on (CPU or GPU)
        
    Returns:
        tuple: (average_total_loss, average_classification_loss, average_sparsity_loss)
    """
    model.train()
    total_loss = 0
    classification_loss_sum = 0
    sparsity_loss_sum = 0
    batch_count = 0
    
    progress_bar = tqdm(train_loader, desc="Training", leave=False)
    
    for images, labels in progress_bar:
        images, labels = images.to(device), labels.to(device)
        
        # Forward pass
        outputs = model(images)
        
        # Calculate classification loss
        ce_loss = criterion(outputs, labels)
        
        # Calculate sparsity regularization loss
        sp_loss = calculate_sparsity_loss(model)
        
        # Total loss = classification loss + λ * sparsity loss
        loss = ce_loss + sparsity_lambda * sp_loss
        
        # Backward pass and optimization
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # Accumulate losses
        total_loss += loss.item()
        classification_loss_sum += ce_loss.item()
        sparsity_loss_sum += sp_loss.item()
        batch_count += 1
        
        progress_bar.set_postfix({
            'loss': loss.item(),
            'ce_loss': ce_loss.item(),
            'sp_loss': sp_loss.item()
        })
    
    avg_total_loss = total_loss / batch_count
    avg_ce_loss = classification_loss_sum / batch_count
    avg_sp_loss = sparsity_loss_sum / batch_count
    
    return avg_total_loss, avg_ce_loss, avg_sp_loss


def evaluate(model, test_loader, criterion, device):
    """
    Evaluate the model on test data.
    
    Args:
        model: PrunableNet instance
        test_loader: DataLoader for test data
        criterion: Classification loss function
        device: Device to run on
        
    Returns:
        tuple: (accuracy, average_loss)
    """
    model.eval()
    correct = 0
    total = 0
    loss_sum = 0
    batch_count = 0
    
    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc="Evaluating", leave=False):
            images, labels = images.to(device), labels.to(device)
            
            # Forward pass
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            # Calculate accuracy
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            loss_sum += loss.item()
            batch_count += 1
    
    accuracy = 100 * correct / total
    avg_loss = loss_sum / batch_count
    
    return accuracy, avg_loss


def train_model(train_loader, test_loader, sparsity_lambda, num_epochs=10, device='cpu'):
    """
    Complete training pipeline for a prunable network.
    
    Args:
        train_loader: DataLoader for training data
        test_loader: DataLoader for test data
        sparsity_lambda: Weight for sparsity loss term
        num_epochs: Number of training epochs
        device: Device to run on
        
    Returns:
        dict: Training history and final results
    """
    # Initialize model, loss, and optimizer
    model = PrunableNet().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    
    # Training history
    history = {
        'train_loss': [],
        'train_ce_loss': [],
        'train_sp_loss': [],
        'test_accuracy': [],
        'test_loss': [],
        'sparsity': [],
        'lambda': sparsity_lambda
    }
    
    print(f"\n{'='*70}")
    print(f"Training with λ = {sparsity_lambda}")
    print(f"{'='*70}\n")
    
    for epoch in range(num_epochs):
        # Train one epoch
        train_loss, ce_loss, sp_loss = train_epoch(
            model, train_loader, criterion, optimizer, sparsity_lambda, device
        )
        
        # Evaluate on test set
        test_acc, test_loss = evaluate(model, test_loader, criterion, device)
        
        # Calculate sparsity
        sparsity = model.get_total_sparsity(threshold=1e-2)
        
        # Store history
        history['train_loss'].append(train_loss)
        history['train_ce_loss'].append(ce_loss)
        history['train_sp_loss'].append(sp_loss)
        history['test_accuracy'].append(test_acc)
        history['test_loss'].append(test_loss)
        history['sparsity'].append(sparsity)
        
        # Learning rate scheduler step
        scheduler.step()
        
        # Print progress
        print(f"Epoch [{epoch+1}/{num_epochs}]")
        print(f"  Train Loss: {train_loss:.4f} (CE: {ce_loss:.4f}, SP: {sp_loss:.4f})")
        print(f"  Test Accuracy: {test_acc:.2f}%")
        print(f"  Sparsity: {sparsity:.2f}%\n")
    
    history['model'] = model
    history['final_test_accuracy'] = test_acc
    history['final_sparsity'] = sparsity
    
    return history


# ============================================================================
# Part 4: Data Loading (CIFAR-10)
# ============================================================================

def load_cifar10_data(batch_size=128):
    """
    Load CIFAR-10 dataset with standard preprocessing.
    
    Args:
        batch_size: Batch size for DataLoader
        
    Returns:
        tuple: (train_loader, test_loader)
    """
    # Data preprocessing
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                           (0.2023, 0.1994, 0.2010))
    ])
    
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                           (0.2023, 0.1994, 0.2010))
    ])
    
    # Download and load datasets
    print("Loading CIFAR-10 dataset...")
    trainset = torchvision.datasets.CIFAR10(
        root='./data', train=True, download=True, transform=train_transform
    )
    testset = torchvision.datasets.CIFAR10(
        root='./data', train=False, download=True, transform=test_transform
    )
    
    # Create data loaders
    train_loader = DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=2)
    test_loader = DataLoader(testset, batch_size=batch_size, shuffle=False, num_workers=2)
    
    print(f"  Training samples: {len(trainset)}")
    print(f"  Test samples: {len(testset)}")
    print(f"  Batch size: {batch_size}\n")
    
    return train_loader, test_loader


# ============================================================================
# Part 5: Visualization and Results Analysis
# ============================================================================

def plot_gate_distribution(model, title="Gate Value Distribution", save_path=None):
    """
    Create a histogram of gate value distribution.
    
    A successful pruning result should show:
    - A large spike near 0 (pruned weights)
    - A cluster of values away from 0 (active weights)
    
    Args:
        model: PrunableNet instance
        title: Plot title
        save_path: Path to save the figure (optional)
    """
    gates = model.get_all_gates().numpy()
    
    plt.figure(figsize=(10, 6))
    plt.hist(gates, bins=50, color='steelblue', edgecolor='black', alpha=0.7)
    plt.xlabel('Gate Value', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.axvline(x=1e-2, color='red', linestyle='--', linewidth=2, label='Pruning Threshold (1e-2)')
    plt.legend(fontsize=10)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved plot to {save_path}")
    
    return plt


def plot_training_history(histories, save_path=None):
    """
    Plot training history for different λ values.
    
    Args:
        histories: List of history dictionaries from train_model()
        save_path: Path to save the figure
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    for history in histories:
        lambda_val = history['lambda']
        label = f"λ = {lambda_val}"
        
        # Plot 1: Test Accuracy
        axes[0, 0].plot(history['test_accuracy'], marker='o', label=label)
        axes[0, 0].set_xlabel('Epoch', fontsize=11)
        axes[0, 0].set_ylabel('Test Accuracy (%)', fontsize=11)
        axes[0, 0].set_title('Test Accuracy vs Epoch', fontsize=12, fontweight='bold')
        axes[0, 0].grid(True, alpha=0.3)
        axes[0, 0].legend()
        
        # Plot 2: Sparsity
        axes[0, 1].plot(history['sparsity'], marker='s', label=label)
        axes[0, 1].set_xlabel('Epoch', fontsize=11)
        axes[0, 1].set_ylabel('Sparsity (%)', fontsize=11)
        axes[0, 1].set_title('Network Sparsity vs Epoch', fontsize=12, fontweight='bold')
        axes[0, 1].grid(True, alpha=0.3)
        axes[0, 1].legend()
        
        # Plot 3: Classification Loss
        axes[1, 0].plot(history['train_ce_loss'], marker='^', label=label)
        axes[1, 0].set_xlabel('Epoch', fontsize=11)
        axes[1, 0].set_ylabel('Classification Loss', fontsize=11)
        axes[1, 0].set_title('Training Classification Loss', fontsize=12, fontweight='bold')
        axes[1, 0].grid(True, alpha=0.3)
        axes[1, 0].legend()
        
        # Plot 4: Total Loss
        axes[1, 1].plot(history['train_loss'], marker='d', label=label)
        axes[1, 1].set_xlabel('Epoch', fontsize=11)
        axes[1, 1].set_ylabel('Total Loss', fontsize=11)
        axes[1, 1].set_title('Total Training Loss (CE + Sparsity)', fontsize=12, fontweight='bold')
        axes[1, 1].grid(True, alpha=0.3)
        axes[1, 1].legend()
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved plot to {save_path}")
    
    return plt


# ============================================================================
# Part 6: Main Execution Script
# ============================================================================

def main():
    """
    Main execution function for the self-pruning neural network experiment.
    """
    print("\n" + "="*70)
    print("SELF-PRUNING NEURAL NETWORK ON CIFAR-10")
    print("="*70)
    
    # Check for GPU availability
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nUsing device: {device}\n")
    
    # Load data
    train_loader, test_loader = load_cifar10_data(batch_size=128)
    
    # Define hyperparameters to test
    lambda_values = [0.0001, 0.001, 0.01]  # [low, medium, high] sparsity encouragement
    num_epochs = 15
    
    # Train models with different λ values
    all_histories = []
    
    for lambda_val in lambda_values:
        history = train_model(
            train_loader, test_loader,
            sparsity_lambda=lambda_val,
            num_epochs=num_epochs,
            device=device
        )
        all_histories.append(history)
    
    # ====== Results Summary ======
    print("\n" + "="*70)
    print("RESULTS SUMMARY")
    print("="*70 + "\n")
    
    results_data = []
    for history in all_histories:
        lambda_val = history['lambda']
        test_acc = history['final_test_accuracy']
        sparsity = history['final_sparsity']
        
        results_data.append({
            'lambda': lambda_val,
            'test_accuracy': test_acc,
            'sparsity': sparsity
        })
        
        print(f"λ = {lambda_val}:")
        print(f"  Final Test Accuracy: {test_acc:.2f}%")
        print(f"  Final Sparsity: {sparsity:.2f}%\n")
    
    # Save results to JSON
    results_path = './results.json'
    with open(results_path, 'w') as f:
        json.dump(results_data, f, indent=4)
    print(f"Results saved to {results_path}\n")
    
    # Create visualizations
    print("Creating visualizations...\n")
    
    # Plot 1: Training history for all λ values
    plot_training_history(all_histories, save_path='./training_history.png')
    
    # Plot 2: Gate distributions for each model
    for i, history in enumerate(all_histories):
        model = history['model']
        lambda_val = history['lambda']
        plot_gate_distribution(
            model,
            title=f'Gate Value Distribution (λ = {lambda_val})',
            save_path=f'./gate_distribution_lambda_{i}.png'
        )
    
    plt.close('all')
    print("\nAll visualizations saved!")
    
    print("\n" + "="*70)
    print("Training complete! Check results.json and PNG files for details.")
    print("="*70 + "\n")
    
    return all_histories


if __name__ == '__main__':
    histories = main()
