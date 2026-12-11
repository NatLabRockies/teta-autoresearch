from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from skl2onnx import to_onnx

import contract
import harness

# --- shared defaults ---
# A coarse label for the kind of model below — "RandomForest", "MLP", "CNN",
# "GRU", "Linear". Free text, recorded with every result so experiments can be
# grouped by family afterwards. Keep it matched to what `build_model` returns.
MODEL_FAMILY = "RandomForest"

# The contract inputs this model uses (see `contract.INPUT_COLUMNS`). The ONNX
# graph always takes all of them; the selection happens inside the graph.
LINK_FEATURES = [
    "speed_mph",
    "grade_percent",
    "miles",
]

ONNX_OPSET = 17


def build_model() -> Pipeline:
    model_params = {
        "n_estimators": 20,
        "max_depth": 10,
        "min_samples_split": 10,
        "random_state": 52,
        "n_jobs": -1,  # use all cores
    }
    select = ColumnTransformer(
        [("keep", "passthrough", contract.column_indices(LINK_FEATURES))]
    )
    return Pipeline(
        [("select", select), ("model", RandomForestRegressor(**model_params))]
    )


def train_one(dataset_id: str) -> None:
    """Fit a model on one dataset and leave it at `harness.model_path(dataset_id)`.

    Called once per dataset in the session. Scoring is not done here: the
    harness hands the saved model to the validator.
    """
    train_df = contract.load_train(dataset_id)
    x_train = contract.build_inputs(train_df)
    y_train = train_df[contract.TARGET].to_numpy(dtype="float32")

    model = build_model()
    model.fit(x_train, y_train)

    onnx_model = to_onnx(model, x_train[:1], target_opset=ONNX_OPSET)
    harness.model_path(dataset_id).write_bytes(onnx_model.SerializeToString())


if __name__ == "__main__":
    harness.run(train_one, model_family=MODEL_FAMILY, features=LINK_FEATURES)
