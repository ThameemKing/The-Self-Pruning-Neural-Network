"""
Configuration File for Self-Pruning Neural Network
===================================================

Centralized configuration for easy hyperparameter tuning.
"""

# ============================================================================
# Data Configuration
# ============================================================================

DATASET = "CIFAR-10"
DATA_DIR = "./data"
NUM_WORKERS = 2
PIN_MEMORY = True

# ============================================================================
# Model Configuration
# ============================================================================

INPUT_SIZE = 3 * 32 * 32  # CIFAR-10: 3 channels × 32×32
HIDDEN_LAYERS = [512, 256, 128]
OUTPUT_SIZE = 10  # 10 classes

# ============================================================================
# Training Configuration
# ============================================================================

BATCH_SIZE = 128
NUM_EPOCHS = 15
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0

# Learning rate scheduler: Cosine annealing
USE_LR_SCHEDULER = True
LR_SCHEDULER_TYPE = "cosine"  # 'cosine' or 'step'
LR_WARMUP_EPOCHS = 0

# ============================================================================
# Optimizer Configuration
# ============================================================================

OPTIMIZER = "adam"  # 'adam', 'sgd', 'adamw'
ADAM_BETA1 = 0.9
ADAM_BETA2 = 0.999
ADAM_EPS = 1e-8

SGD_MOMENTUM = 0.9
SGD_NESTEROV = True

# ============================================================================
# Sparsity Regularization Configuration
# ============================================================================

# Lambda values to test (trade-off between accuracy and sparsity)
LAMBDA_VALUES = [0.0001, 0.001, 0.01]

# Gate sparsity threshold (gates below this are considered pruned)
SPARSITY_THRESHOLD = 1e-2

# ============================================================================
# Evaluation Configuration
# ============================================================================

EVAL_INTERVAL = 1  # Evaluate every N epochs
SAVE_BEST_MODEL = True
BEST_MODEL_DIR = "./models"

# ============================================================================
# Pruning Configuration
# ============================================================================

# Gate initialization strategy
GATE_INIT_VALUE = 1.0  # Higher values start with more active gates
GATE_INIT_SCALE = 0.01  # Scale for random initialization

# Gate activation function (only sigmoid is implemented)
GATE_ACTIVATION = "sigmoid"

# ============================================================================
# Visualization Configuration
# ============================================================================

PLOT_GATE_HISTOGRAM = True
PLOT_TRAINING_CURVES = True
PLOT_DPI = 300
PLOT_SIZE = (10, 6)

# ============================================================================
# Logging Configuration
# ============================================================================

LOG_INTERVAL = 10  # Print stats every N batches
VERBOSE = True

# ============================================================================
# Device Configuration
# ============================================================================

USE_GPU = True  # Automatically use GPU if available
DEVICE = "auto"  # 'auto', 'cpu', 'cuda'

# ============================================================================
# Reproducibility
# ============================================================================

SEED = 42
DETERMINISTIC = True

# ============================================================================
# Advanced Configuration
# ============================================================================

# Gradient clipping
USE_GRADIENT_CLIP = False
GRADIENT_CLIP_VALUE = 1.0

# Data augmentation for training
USE_DATA_AUGMENT = True
AUGMENT_HORIZONTAL_FLIP = True
AUGMENT_RANDOM_CROP = True
AUGMENT_CROP_PADDING = 4

# Dropout for regularization (not applied in baseline, but available)
USE_DROPOUT = False
DROPOUT_RATE = 0.5

# ============================================================================
# Checkpoint Configuration
# ============================================================================

SAVE_CHECKPOINTS = True
CHECKPOINT_DIR = "./checkpoints"
CHECKPOINT_INTERVAL = 5  # Save every N epochs

# ============================================================================
# Results Configuration
# ============================================================================

RESULTS_DIR = "./results"
SAVE_RESULTS_JSON = True
SAVE_TRAINING_HISTORY = True
