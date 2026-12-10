"""
Global Configuration and Constants for MMH_Doan Secure Federated Learning Project.
Contract-First specifications for Toy CNN, MedMNIST dataset, and Federated Training.
"""

from pathlib import Path
from dataclasses import dataclass
from typing import Dict, Tuple


# Core Paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"

# Ensure data directory exists
DATA_DIR.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class ModelConfig:
    """Toy CNN Architecture and Payload Constants"""
    TOTAL_PARAMS: int = 44400
    PARAM_DTYPE_BYTES: int = 4  # float32
    PAYLOAD_BYTES: int = 44400 * 4  # 177,600 bytes (~173.44 KB)
    INPUT_CHANNELS: int = 1
    INPUT_HEIGHT: int = 28
    INPUT_WIDTH: int = 28
    NUM_CLASSES: int = 2  # 0: Normal, 1: Pneumonia
    
    # Layer Dimensions
    CONV1_CHANNELS: int = 16
    CONV1_KERNEL: int = 3
    CONV1_PAD: int = 1
    
    CONV2_CHANNELS: int = 32
    CONV2_KERNEL: int = 3
    CONV2_PAD: int = 1
    
    FLATTEN_DIM: int = 32 * 7 * 7  # 1,568
    FC1_OUT_FEATURES: int = 64
    FC2_OUT_FEATURES: int = 2


@dataclass(frozen=True)
class DatasetConfig:
    """MedMNIST PneumoniaMNIST Benchmark Constants"""
    DATASET_NAME: str = "pneumoniamnist"
    TOTAL_SAMPLES: int = 5856           # train + val + test of the official MedMNIST release
    # Official split sizes. Only the train split is partitioned to hospitals; val is
    # reserved as held-out validation (F12 gate) and test as the final evaluation set,
    # so neither is ever seen during local training.
    TRAIN_SAMPLES: int = 4708
    VAL_SAMPLES: int = 524
    TEST_SAMPLES: int = 624
    DIRICHLET_ALPHA: float = 0.5
    DEFAULT_SEED: int = 42
    
    # Hospital Cohort Specification (3 hospitals)
    HOSPITAL_IDS: Tuple[str, ...] = (
        "hospital_bach_mai",
        "hospital_cho_ray",
        "hospital_hue"
    )
    TARGET_PROPORTIONS: Tuple[float, ...] = (0.41, 0.41, 0.18)


@dataclass(frozen=True)
class TrainingConfig:
    """Federated Learning Local SGD Hyperparameters"""
    LOCAL_EPOCHS: int = 3
    BATCH_SIZE: int = 32
    LEARNING_RATE: float = 0.01
    MOMENTUM: float = 0.9
    WEIGHT_DECAY: float = 1e-4
    CLIPPING_THRESHOLD: float = 1.5


