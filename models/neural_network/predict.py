import sys
from pathlib import Path
from functools import partial

# keep standalone execution working while using project-package imports
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from models import model_utils


from data_utils import get_x_only


predict_from_csv = partial(model_utils.predict_from_csv, get_x_only=get_x_only)


if __name__ == "__main__":
    args = model_utils.parse_prediction_args()
    predict_from_csv(args.model, args.csv, args.output)
