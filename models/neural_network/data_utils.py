import sys
from pathlib import Path
from functools import partial

# keep standalone execution working while using project-package imports
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from models import model_utils


from config import FEATURE_COLUMNS, RANDOM_STATE, TARGET_COLUMN, TEST_SIZE, VAL_SIZE


load_dataset = partial(
    model_utils.load_tabular_dataset,
    feature_columns=FEATURE_COLUMNS,
    target_column=TARGET_COLUMN,
)


split_dataset = partial(
    model_utils.split_dataframe_dataset,
    test_size=TEST_SIZE,
    val_size=VAL_SIZE,
    random_state=RANDOM_STATE,
)


get_xy = partial(model_utils.get_xy, feature_columns=FEATURE_COLUMNS, target_column=TARGET_COLUMN)


get_x_only = partial(model_utils.get_x_only, feature_columns=FEATURE_COLUMNS)
