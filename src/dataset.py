import torch
import pandas as pd

def generate_dataset(p=113):
    dataset = []

    for a in range(p):
        for b in range(p):
            c = (a + b) % p
            dataset.append([a,b,c])

    df = pd.DataFrame(dataset, columns=["a", "b", "c"])
    df.to_csv(f"data/modular_addition_{p}.csv", index=False)

def load_dataset(p=113):
    df = pd.read_csv(f"data/modular_addition_{p}.csv")
    return torch.tensor(df.to_numpy(), dtype=torch.long)

def split_dataset(dataset, train_fraction=0.3, seed=42):
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(dataset), generator=generator)

    split = int(len(dataset) * train_fraction)

    train_data = dataset[indices[:split]]
    test_data = dataset[indices[split:]]

    X_train = train_data[:, :2]
    y_train = train_data[:, 2]

    X_test = test_data[:, :2]
    y_test = test_data[:, 2]

    return X_train, y_train, X_test, y_test