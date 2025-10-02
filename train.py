import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Dataset
import numpy as np
import random
import argparse
from typing import Tuple, Optional

# ----------------------
# 1. Define dataset with structured novelty (e.g., Fashion-MNIST)
# ----------------------
class MNISTWithNovelty(Dataset):
    """
    A PyTorch Dataset that wraps MNIST and injects a specified fraction of "novelty" 
    images from another dataset (e.g., Fashion-MNIST) with incorrect random labels.
    """
    def __init__(self, train: bool = True, novelty_fraction: float = 0.1):
        """
        Args:
            train (bool): If True, creates the training set, otherwise the test set.
                          Novelty is only injected into the training set.
            novelty_fraction (float): The fraction of the dataset to be replaced with novelty items.
        """
        # Load the base MNIST dataset
        mnist_data = datasets.MNIST('./data', train=train, download=True)
        
        self.base_data = mnist_data.data.unsqueeze(1).float() / 255.0  # Add channel dim and normalize
        self.base_targets = mnist_data.targets

        if train and novelty_fraction > 0:
            self._inject_novelty(novelty_fraction)

    def _inject_novelty(self, fraction: float):
        """Injects novelty data from Fashion-MNIST."""
        num_base = len(self.base_data)
        num_novelty = int(num_base * fraction)
        
        print(f"Injecting {num_novelty} novelty samples into the training data...")

        # Load Fashion-MNIST as the source of novelty
        fashion_mnist = datasets.FashionMNIST('./data', train=True, download=True)
        
        # Get random indices for novelty images
        novelty_indices = torch.randperm(len(fashion_mnist.data))[:num_novelty]
        novelty_imgs = fashion_mnist.data[novelty_indices].unsqueeze(1).float() / 255.0
        
        # Assign random incorrect labels (0-9) to the novelty images
        novelty_labels = torch.randint(0, 10, (num_novelty,))
        
        # Combine base data with novelty data
        self.base_data = torch.cat([self.base_data, novelty_imgs])
        self.base_targets = torch.cat([self.base_targets, novelty_labels])

    def __len__(self) -> int:
        return len(self.base_data)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.base_data[idx], self.base_targets[idx]

# ----------------------
# 2. Simple CNN encoder + classifier
# ----------------------
class Encoder(nn.Module):
    """Encodes a 28x28 image into a normalized embedding vector."""
    def __init__(self, emb_dim: int = 64):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, 3, 1, 1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, 1, 1), nn.ReLU(), nn.MaxPool2d(2)
        )
        self.fc = nn.Linear(64 * 7 * 7, emb_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv(x).view(x.size(0), -1)
        # Normalizing embeddings is good practice for similarity-based lookups
        return F.normalize(self.fc(h), dim=1)

class Classifier(nn.Module):
    """Classifies an embedding vector into one of the n_classes."""
    def __init__(self, emb_dim: int = 64, n_classes: int = 10):
        super().__init__()
        self.fc = nn.Linear(emb_dim, n_classes)

    def forward(self, emb: torch.Tensor) -> torch.Tensor:
        return self.fc(emb)

# ----------------------
# 3. Hippocampus memory (kNN store with replay)
# ----------------------
class Hippocampus:
    """
    A fixed-capacity memory store that implements k-Nearest Neighbors lookup.
    It stores embeddings and labels for low-confidence samples and can be
    queried for predictions or sampled for memory replay.
    """
    def __init__(self, capacity: int, emb_dim: int):
        self.capacity = capacity
        self.emb_dim = emb_dim
        # Store keys and labels on the CPU to save GPU memory
        self.keys = torch.zeros((capacity, emb_dim), dtype=torch.float32)
        self.labels = -1 * torch.ones(capacity, dtype=torch.long)
        self.ptr = 0
        self.size = 0

    def insert(self, emb: torch.Tensor, labels: torch.Tensor):
        """Inserts a batch of embeddings and labels into the memory buffer."""
        for e, l in zip(emb, labels):
            i = self.ptr % self.capacity
            self.keys[i] = e.detach().cpu()
            self.labels[i] = l.detach().cpu()
            self.ptr += 1
            self.size = min(self.size + 1, self.capacity)

    def predict(self, emb: torch.Tensor, k: int = 1) -> Optional[torch.Tensor]:
        """
        Predicts labels for a batch of embeddings using k-NN.
        This implementation is fully vectorized for efficiency.
        """
        if self.size == 0:
            return None
        
        # Calculate cosine similarity (dot product of normalized vectors)
        # Move embeddings to CPU for the calculation
        sims = emb.cpu() @ self.keys[:self.size].T
        
        # Find the top k most similar keys in memory
        topk_indices = sims.topk(k, dim=1).indices
        
        # Gather the labels of the top k neighbors
        batch_top_labels = self.labels[topk_indices]
        
        # Perform a majority vote (mode) to get the predicted label
        pred_labels, _ = torch.mode(batch_top_labels, dim=1)
        return pred_labels

    def sample(self, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Samples a random batch of memories for replay."""
        sample_size = min(batch_size, self.size)
        indices = torch.randperm(self.size)[:sample_size]
        return self.keys[indices], self.labels[indices]

# ----------------------
# 4. Training and evaluation
# ----------------------
def train_model(args: argparse.Namespace, use_hippocampus: bool, hippocampus_start_epoch: int = 2):
    """
    Main function to train and evaluate the model.

    Includes the 'Delayed Onset' strategy, where the hippocampus is only
    activated after a specified number of initial epochs.

    Args:
        args (argparse.Namespace): Command-line arguments and hyperparameters.
        use_hippocampus (bool): Flag to enable or disable the hippocampus module.
        hippocampus_start_epoch (int): The epoch at which to start using the
                                       hippocampus for storing and recalling.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Dataset and DataLoader setup
    # Note: MNISTWithNovelty is your custom class from before.
    train_ds = MNISTWithNovelty(train=True, novelty_fraction=args.novelty_fraction)
    test_ds = datasets.MNIST('./data', train=False, transform=transforms.ToTensor())
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False)

    # Model, Optimizer, and Loss setup
    encoder = Encoder(emb_dim=args.emb_dim).to(device)
    clf = Classifier(emb_dim=args.emb_dim).to(device)
    opt = optim.Adam(list(encoder.parameters()) + list(clf.parameters()), lr=args.lr)

    hippocampus = Hippocampus(args.hippocampus_capacity, args.emb_dim) if use_hippocampus else None
    criterion = nn.CrossEntropyLoss()

    print(f"\n--- Starting Training ({'With' if use_hippocampus else 'Without'} Hippocampus) ---")
    if use_hippocampus:
        # Note: We use epoch+1 for 1-based indexing in prints.
        print(f"Hippocampus will activate at the start of Epoch {hippocampus_start_epoch + 1}")

    # --- MAIN TRAINING LOOP ---
    for epoch in range(args.epochs):
        encoder.train()
        clf.train()

        # --- NEW: Delayed Onset Logic ---
        # This flag controls all hippocampus activity for the current epoch.
        use_hippocampus_this_epoch = use_hippocampus and epoch >= hippocampus_start_epoch

        for i, (x, y) in enumerate(train_loader):
            x, y = x.to(device), y.to(device)
            emb = encoder(x)

            # --- Hippocampus Gating Logic (Training) ---
            if use_hippocampus_this_epoch:
                logits_main = clf(emb)
                probs = F.softmax(logits_main, dim=1)
                conf, _ = probs.max(1)

                # Mask for low-confidence samples to be sent to hippocampus
                mask = conf < args.confidence_threshold

                if mask.any():
                    hippocampus.insert(emb[mask], y[mask])

                # The main model trains only on the high-confidence samples
                x_train, y_train, emb_train = x[~mask], y[~mask], emb[~mask]

                # If the entire batch was low-confidence, nothing is left to train on
                if x_train.size(0) == 0:
                    continue
                
                logits = clf(emb_train)

            else:
                # Before the start epoch, the main model trains on the full batch
                logits = clf(emb)
                y_train = y # Use original labels for the loss function

            loss = criterion(logits, y_train)
            opt.zero_grad()
            loss.backward()
            opt.step()

            # --- Memory Replay Logic ---
            if use_hippocampus_this_epoch and i > 0 and i % args.replay_every == 0 and hippocampus.size >= args.replay_batch_size:
                replay_keys, replay_labels = hippocampus.sample(args.replay_batch_size)
                replay_keys, replay_labels = replay_keys.to(device), replay_labels.to(device)

                logits_replay = clf(replay_keys)
                loss_replay = criterion(logits_replay, replay_labels)
                opt.zero_grad()
                loss_replay.backward()
                opt.step()

        # --- VALIDATION LOOP ---
        encoder.eval()
        clf.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for x, y in test_loader:
                x, y = x.to(device), y.to(device)
                emb = encoder(x)
                logits = clf(emb)
                preds = logits.argmax(1)

                # --- Hippocampus Gating Logic (Inference) ---
                if use_hippocampus_this_epoch:
                    probs = F.softmax(logits, dim=1)
                    conf, _ = probs.max(1)
                    mask = conf < args.confidence_threshold

                    if mask.any():
                        hip_preds = hippocampus.predict(emb[mask], k=args.k_neighbors)
                        if hip_preds is not None:
                            preds[mask] = hip_preds.to(device)

                correct += (preds == y).sum().item()
                total += y.size(0)

        acc = correct / total
        hippo_size = hippocampus.size if hippocampus is not None else 0
        
        # Updated print statement to show activation status
        activation_status = "(Active)" if use_hippocampus_this_epoch else "(Inactive)"
        print(f"Epoch {epoch+1}/{args.epochs}, Acc: {acc:.4f}, Hippocampus Size: {hippo_size}/{args.hippocampus_capacity} {activation_status}")

    return acc

def main(args):
    """Main execution function to run both experiments."""
    # --- Run 1: Baseline model without hippocampus ---
    print("Running baseline model (no hippocampus)...")
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    # The start epoch doesn't matter for the baseline, so we don't pass it.
    acc_no_hipp = train_model(args, use_hippocampus=False)

    # --- Run 2: Model with hippocampus ---
    print("\nRunning model with hippocampus layer...")
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    # --- UPDATE THIS CALL ---
    # Pass the new argument to the function for the hippocampus run.
    acc_with_hipp = train_model(
        args, 
        use_hippocampus=True, 
        hippocampus_start_epoch=args.hippocampus_start_epoch
    )

    print("\n" + "="*50)
    print("                      RESULTS")
    print("="*50)
    print(f"Novelty Fraction in Training Data: {args.novelty_fraction*100:.1f}%")
    print(f"Hippocampus Activation Epoch: {args.hippocampus_start_epoch}")
    print(f"Final Accuracy (Baseline):      {acc_no_hipp:.4f}")
    print(f"Final Accuracy (w/ Hippocampus):  {acc_with_hipp:.4f}")
    print("="*50)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Simulate Hippocampus vs. Neocortex Learning")
    # General arguments
    parser.add_argument('--epochs', type=int, default=10, help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=64, help='Training batch size')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--emb-dim', type=int, default=64, help='Dimension of the embedding space')
    parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility')
    
    # Experiment-specific arguments
    parser.add_argument('--novelty-fraction', type=float, default=0.03, help='Fraction of training data to replace with novelty items (0.0 to 1.0)')
    
    # Hippocampus-specific arguments
    parser.add_argument('--hippocampus-capacity', type=int, default=2000, help='Capacity of the hippocampus memory')
    parser.add_argument('--confidence-threshold', type=float, default=0.90, help='Confidence threshold below which samples are sent to hippocampus')
    parser.add_argument('--k-neighbors', type=int, default=7, help='Number of neighbors (k) for k-NN prediction')
    parser.add_argument('--replay-every', type=int, default=200, help='Perform memory replay every N batches')
    parser.add_argument('--replay-batch-size', type=int, default=32, help='Batch size for memory replay')
    parser.add_argument('--hippocampus-start-epoch', type=int, default=2, help='Epoch to start activating the hippocampus (1-based index)')
    
    args = parser.parse_args()
    main(args)