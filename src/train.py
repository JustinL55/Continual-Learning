
import argparse
import csv
from pathlib import Path

import torch
import torch.nn as nn
from tqdm import tqdm

from dataset import load_dataset, split_dataset
from model import GrokkingTransformer


def evaluate(model, X, y, loss_fn):
    model.eval()

    with torch.no_grad():
        logits = model(X)
        loss = loss_fn(logits.double(), y).item()
        predictions = logits.argmax(dim=1)
        accuracy = (predictions == y).float().mean().item()

    return loss, accuracy


def train(epochs=40000, run_name="baseline", seed=42):

    # Experimental configuration
    p = 113
    train_fraction = 0.3
    lr = 0.001
    weight_decay = 1.0
    save_every = 100

    torch.manual_seed(seed)

    # Device configuration
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Output directories
    checkpoint_dir = Path("checkpoints") / run_name
    results_dir = Path("results") / run_name

    checkpoint_dir.mkdir(parents=True, exist_ok=False)
    results_dir.mkdir(parents=True, exist_ok=False)

    # Load and split dataset
    dataset = load_dataset(p)

    X_train, y_train, X_test, y_test = split_dataset(
        dataset, train_fraction, seed
    )

    # Preserve the exact experimental split
    torch.save(
        {
            "X_train": X_train,
            "y_train": y_train,
            "X_test": X_test,
            "y_test": y_test
        },
        checkpoint_dir / "dataset.pt"
    )

    X_train = X_train.to(device)
    y_train = y_train.to(device)
    X_test = X_test.to(device)
    y_test = y_test.to(device)

    # Initialize model
    model = GrokkingTransformer(p=p).to(device)

    # Loss function
    loss_fn = nn.CrossEntropyLoss()

    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay,
        betas=(0.9, 0.98)
    )

    # Learning rate warmup
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: min(step / 10, 1)
    )

    # Store experimental configuration
    config = {
        "p": p,
        "train_fraction": train_fraction,
        "seed": seed,
        "epochs": epochs,
        "lr": lr,
        "weight_decay": weight_decay,
        "betas": (0.9, 0.98),
        "warmup_steps": 10
    }

    def save_checkpoint(epoch):
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "config": config
            },
            checkpoint_dir / f"epoch_{epoch:05d}.pt"
        )

    # Save the randomly initialized model
    save_checkpoint(0)

    # Training loop
    with open(results_dir / "metrics.csv", "w", newline="") as file:

        writer = csv.writer(file)

        writer.writerow([
            "epoch",
            "train_loss",
            "train_accuracy",
            "test_loss",
            "test_accuracy"
        ])

        progress = tqdm(range(1, epochs + 1))

        for epoch in progress:

            model.train()

            optimizer.zero_grad()

            logits = model(X_train)

            loss = loss_fn(logits.double(), y_train)

            loss.backward()

            optimizer.step()
            scheduler.step()

            # Evaluate and save checkpoints
            if (
                epoch % save_every == 0
                or (epoch <= 1000 and epoch % 10 == 0)
                or epoch == epochs
            ):

                train_loss, train_acc = evaluate(
                    model, X_train, y_train, loss_fn
                )

                test_loss, test_acc = evaluate(
                    model, X_test, y_test, loss_fn
                )

                writer.writerow([
                    epoch,
                    train_loss,
                    train_acc,
                    test_loss,
                    test_acc
                ])

                file.flush()

                save_checkpoint(epoch)

                progress.set_postfix(
                    train_acc=f"{train_acc:.2%}",
                    test_acc=f"{test_acc:.2%}",
                    loss=f"{train_loss:.6f}"
                )

    print("Training complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--epochs", type=int, default=40000)
    parser.add_argument("--run-name", default="baseline")
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    train(
        epochs=args.epochs,
        run_name=args.run_name,
        seed=args.seed
    )
