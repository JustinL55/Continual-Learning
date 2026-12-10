# Continual Learning

Independent research journal on continual learning, generalization, and neural reasoning.

- [Paper reading log](papers/README.md)
- [Research journal — December 8, 2026](journal/2026-12-08.md)
- [Research journal — December 9, 2026: Experiment 001](journal/2026-12-09.md)
- [Open research questions](research-questions.md)

Current focus: mechanistic interpretability of grokking, followed by sequential learning and catastrophic forgetting.

## Experimental progress

- **Experiment 001 — Grokking reproduction:** successful initial run (seed 42). First recorded perfect training accuracy at epoch 150 and perfect held-out accuracy at epoch 9,700. [Experiment journal](journal/2026-12-09.md) · [Metrics](results/baseline/metrics.csv) · [Accuracy plot](results/baseline/accuracy.png).
- Next: Fourier analysis of saved model checkpoints and circuit-level progress measures.

The result is from one seed; robustness and mechanistic conclusions remain to be established.
