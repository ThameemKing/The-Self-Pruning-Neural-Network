"""
Unit Tests for Self-Pruning Neural Network
===========================================

Tests to verify correctness of implementation before full training.
"""

import torch
import torch.nn as nn
import sys


def test_prunable_linear():
    """Test PrunableLinear layer correctness."""
    print("\n" + "="*70)
    print("TEST 1: PrunableLinear Layer")
    print("="*70)
    
    from self_pruning_network import PrunableLinear
    
    # Create layer
    layer = PrunableLinear(10, 5)
    
    # Test forward pass
    print("\n1.1 Forward Pass:")
    x = torch.randn(2, 10)  # Batch size 2
    out = layer(x)
    assert out.shape == (2, 5), f"Expected shape (2, 5), got {out.shape}"
    print("  ✓ Output shape correct: (2, 5)")
    
    # Test gates are in [0, 1]
    print("\n1.2 Gate Values:")
    gates = layer.get_gates()
    assert gates.min() >= 0 and gates.max() <= 1, "Gates should be in [0, 1]"
    print(f"  ✓ Gate range: [{gates.min():.4f}, {gates.max():.4f}]")
    
    # Test gradient flow
    print("\n1.3 Gradient Flow:")
    loss = out.sum()
    loss.backward()
    assert layer.weight.grad is not None, "Weight gradients missing"
    assert layer.gate_scores.grad is not None, "Gate gradients missing"
    print(f"  ✓ Weight gradients: {layer.weight.grad.abs().mean():.6f}")
    print(f"  ✓ Gate gradients: {layer.gate_scores.grad.abs().mean():.6f}")
    
    # Test sparsity calculation
    print("\n1.4 Sparsity Calculation:")
    sparsity = layer.get_sparsity(threshold=0.5)
    print(f"  ✓ Sparsity (threshold=0.5): {sparsity:.2f}%")
    assert 0 <= sparsity <= 100, "Sparsity should be 0-100%"
    
    print("\n✓ PrunableLinear Layer: ALL TESTS PASSED\n")
    return True


def test_prunable_net():
    """Test PrunableNet architecture."""
    print("="*70)
    print("TEST 2: PrunableNet Architecture")
    print("="*70)
    
    from self_pruning_network import PrunableNet
    
    # Create network
    model = PrunableNet()
    
    # Test forward pass
    print("\n2.1 Forward Pass:")
    x = torch.randn(4, 3, 32, 32)  # CIFAR-10 batch
    out = model(x)
    assert out.shape == (4, 10), f"Expected shape (4, 10), got {out.shape}"
    print("  ✓ Output shape correct: (4, 10)")
    
    # Test total sparsity
    print("\n2.2 Total Sparsity:")
    sparsity = model.get_total_sparsity()
    print(f"  ✓ Network sparsity: {sparsity:.2f}%")
    assert 0 <= sparsity <= 100, "Sparsity should be 0-100%"
    
    # Test gate collection
    print("\n2.3 Gate Collection:")
    gates = model.get_all_gates()
    print(f"  ✓ Total gates collected: {gates.numel()}")
    assert gates.numel() > 0, "Should collect gates"
    
    # Verify all gates are in [0, 1]
    assert gates.min() >= 0 and gates.max() <= 1, "All gates should be in [0, 1]"
    print(f"  ✓ Gate range: [{gates.min():.4f}, {gates.max():.4f}]")
    
    print("\n✓ PrunableNet Architecture: ALL TESTS PASSED\n")
    return True


def test_sparsity_loss():
    """Test sparsity loss calculation."""
    print("="*70)
    print("TEST 3: Sparsity Loss Calculation")
    print("="*70)
    
    from self_pruning_network import PrunableNet, calculate_sparsity_loss
    
    model = PrunableNet()
    
    # Forward pass
    print("\n3.1 Loss Calculation:")
    x = torch.randn(4, 3, 32, 32)
    out = model(x)
    
    # Calculate sparsity loss
    sp_loss = calculate_sparsity_loss(model)
    print(f"  ✓ Sparsity loss: {sp_loss.item():.6f}")
    
    # Test gradient
    sp_loss.backward()
    print("\n3.2 Gradient Flow:")
    for name, param in model.named_parameters():
        if 'gate_scores' in name:
            if param.grad is not None:
                print(f"  ✓ {name}: grad = {param.grad.abs().mean():.6f}")
            else:
                print(f"  ✗ {name}: NO GRADIENT")
                return False
    
    print("\n✓ Sparsity Loss: ALL TESTS PASSED\n")
    return True


def test_training_step():
    """Test one training step."""
    print("="*70)
    print("TEST 4: Training Step")
    print("="*70)
    
    import torch.optim as optim
    from self_pruning_network import PrunableNet, calculate_sparsity_loss
    
    model = PrunableNet()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    # Forward pass
    print("\n4.1 Forward Pass:")
    x = torch.randn(4, 3, 32, 32)
    y = torch.randint(0, 10, (4,))
    
    out = model(x)
    ce_loss = criterion(out, y)
    sp_loss = calculate_sparsity_loss(model)
    
    print(f"  ✓ Classification loss: {ce_loss.item():.4f}")
    print(f"  ✓ Sparsity loss: {sp_loss.item():.6f}")
    
    # Backward pass
    print("\n4.2 Backward Pass:")
    lambda_val = 0.001
    total_loss = ce_loss + lambda_val * sp_loss
    print(f"  ✓ Total loss: {total_loss.item():.4f}")
    
    optimizer.zero_grad()
    total_loss.backward()
    print("  ✓ Backward pass completed")
    
    # Optimizer step
    print("\n4.3 Optimizer Step:")
    grad_norm = sum(p.grad.norm().item()**2 for p in model.parameters() if p.grad is not None) ** 0.5
    print(f"  ✓ Gradient norm: {grad_norm:.6f}")
    
    optimizer.step()
    print("  ✓ Optimizer step completed")
    
    print("\n✓ Training Step: ALL TESTS PASSED\n")
    return True


def test_device_compatibility():
    """Test GPU/CPU compatibility."""
    print("="*70)
    print("TEST 5: Device Compatibility")
    print("="*70)
    
    from self_pruning_network import PrunableNet
    
    # Test on CPU
    print("\n5.1 CPU Testing:")
    model_cpu = PrunableNet().cpu()
    x_cpu = torch.randn(2, 3, 32, 32).cpu()
    out_cpu = model_cpu(x_cpu)
    print(f"  ✓ CPU forward pass: {out_cpu.shape}")
    
    # Test on GPU if available
    if torch.cuda.is_available():
        print("\n5.2 GPU Testing:")
        model_gpu = PrunableNet().cuda()
        x_gpu = torch.randn(2, 3, 32, 32).cuda()
        out_gpu = model_gpu(x_gpu)
        print(f"  ✓ GPU forward pass: {out_gpu.shape}")
        print(f"  ✓ GPU memory allocated: {torch.cuda.memory_allocated() / 1e6:.1f} MB")
    else:
        print("\n5.2 GPU Testing: SKIPPED (no GPU available)")
    
    print("\n✓ Device Compatibility: ALL TESTS PASSED\n")
    return True


def test_edge_cases():
    """Test edge cases and robustness."""
    print("="*70)
    print("TEST 6: Edge Cases")
    print("="*70)
    
    from self_pruning_network import PrunableNet
    
    model = PrunableNet()
    
    # Small batch
    print("\n6.1 Small Batch:")
    x = torch.randn(1, 3, 32, 32)
    out = model(x)
    assert out.shape == (1, 10), "Should handle batch size 1"
    print("  ✓ Batch size 1: OK")
    
    # Large batch
    print("\n6.2 Large Batch:")
    x = torch.randn(256, 3, 32, 32)
    out = model(x)
    assert out.shape == (256, 10), "Should handle large batches"
    print("  ✓ Batch size 256: OK")
    
    # Zero input
    print("\n6.3 Zero Input:")
    x = torch.zeros(4, 3, 32, 32)
    out = model(x)
    assert out.shape == (4, 10), "Should handle zero input"
    assert not torch.isnan(out).any(), "Should not produce NaN"
    print("  ✓ Zero input: OK")
    
    # Negative input
    print("\n6.4 Negative Input:")
    x = torch.randn(4, 3, 32, 32) * -1
    out = model(x)
    assert out.shape == (4, 10), "Should handle negative input"
    assert not torch.isnan(out).any(), "Should not produce NaN"
    print("  ✓ Negative input: OK")
    
    print("\n✓ Edge Cases: ALL TESTS PASSED\n")
    return True


def run_all_tests():
    """Run all tests."""
    print("\n" + "="*70)
    print("SELF-PRUNING NEURAL NETWORK - UNIT TESTS")
    print("="*70)
    
    tests = [
        test_prunable_linear,
        test_prunable_net,
        test_sparsity_loss,
        test_training_step,
        test_device_compatibility,
        test_edge_cases,
    ]
    
    passed = 0
    failed = 0
    
    for test in tests:
        try:
            if test():
                passed += 1
        except Exception as e:
            print(f"\n✗ TEST FAILED: {str(e)}\n")
            failed += 1
    
    # Summary
    print("="*70)
    print("TEST SUMMARY")
    print("="*70)
    print(f"✓ Passed: {passed}")
    print(f"✗ Failed: {failed}")
    print(f"Total: {passed + failed}")
    print("="*70 + "\n")
    
    if failed == 0:
        print("🎉 ALL TESTS PASSED! Ready for training.\n")
        return True
    else:
        print("⚠️ SOME TESTS FAILED! Fix issues before training.\n")
        return False


if __name__ == '__main__':
    success = run_all_tests()
    sys.exit(0 if success else 1)
