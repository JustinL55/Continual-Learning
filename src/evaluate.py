import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("results/baseline/metrics.csv")

plt.figure(figsize=(10, 6))

plt.plot(df["epoch"], df["train_accuracy"], label="Training Accuracy")
plt.plot(df["epoch"], df["test_accuracy"], label="Test Accuracy")

plt.xscale("log")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Modular Addition - Grokking")
plt.legend()
plt.grid(alpha=0.3)

plt.savefig("results/baseline/accuracy.png", dpi=300)
plt.show()