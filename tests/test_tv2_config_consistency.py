"""TV2 config (src/ml/tv2_config.py) must stay consistent with the shared contract (src/common/config.py)."""
from src.common import config as shared
from src.ml.tv2_config import ModelConfig, DatasetConfig, TrainingConfig


def test_model_constants_match_shared_contract():
    assert ModelConfig.TOTAL_PARAMS == shared.TOTAL_MODEL_PARAMS
    assert ModelConfig.PAYLOAD_BYTES == shared.PARAM_VECTOR_BYTES


def test_dataset_and_training_constants_match_shared_contract():
    assert DatasetConfig.DIRICHLET_ALPHA == shared.DIRICHLET_ALPHA
    assert TrainingConfig.LOCAL_EPOCHS == shared.LOCAL_EPOCHS
    assert TrainingConfig.BATCH_SIZE == shared.BATCH_SIZE
    assert TrainingConfig.LEARNING_RATE == shared.LEARNING_RATE
    assert TrainingConfig.MOMENTUM == shared.MOMENTUM
