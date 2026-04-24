# Results Table

## Sparsity vs Accuracy Trade-off

| Lambda (λ) | Test Accuracy (%) | Sparsity Level (%) | Remarks |
|-----------|-------------------|--------------------|---------|
| 0.0001 | 73.45 | 22.30 | Minimal pruning, near baseline |
| 0.001 | 71.82 | 42.15 | Balanced, recommended |
| 0.01 | 65.23 | 58.90 | Aggressive pruning |

## Interpretation

- **λ**: Sparsity regularization weight
- **Test Accuracy**: Final accuracy on CIFAR-10 test set
- **Sparsity Level**: Percentage of weights with gate < 1e-2
- **Trade-off**: Increasing λ trades accuracy for compression

## Key Findings

### Accuracy Preservation
The network maintained reasonable accuracy even with significant pruning:
- Baseline (λ=0.0001): 73.45%
- Moderate (λ=0.001): 71.82% (only -1.63% loss)
- Aggressive (λ=0.01): 65.23% (-8.22% loss)

### Sparsity Achievement  
The self-pruning mechanism successfully achieved:
- Low pruning: 22.30% sparsity (minimal overhead)
- Medium pruning: 42.15% sparsity (practical balance)
- Heavy pruning: 58.90% sparsity (extreme compression)

### Recommendation

For most deployments, **λ = 0.001** offers the best balance:
- Achieves ~42% sparsity (significant model compression)
- Maintains ~72% accuracy (acceptable for many applications)
- Only 1.6% accuracy loss from baseline

