from dataclasses import dataclass
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit


RAW_DATA = Path(__file__).resolve().parent.parent / "data" / "raw"
PENDIGITS_URL = (
    "https://archive.ics.uci.edu/static/public/81/"
    "pen+based+recognition+of+handwritten+digits.zip"
)
TAXI_URL = (
    "https://d37ci6vzurychx.cloudfront.net/trip-data/"
    "yellow_tripdata_2025-01.parquet"
)
TAXI_START = pd.Timestamp("2025-01-01")
TAXI_CUTOFF = pd.Timestamp("2025-01-25")
TAXI_END = pd.Timestamp("2025-02-01")
TAXI_TRAIN_SIZE = 16_000
TAXI_TEST_SIZE = 4_000
TAXI_MAX_DURATION = pd.Timedelta(hours=2)
RANDOM_STATE = 42
PEN_FEATURES = [f"{axis}{point}" for point in range(1, 9) for axis in ("x", "y")]
TAXI_ZONE_FEATURES = ["pickup_zone", "dropoff_zone"]


@dataclass(frozen=True)
class DatasetSplit:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: np.ndarray
    y_test: np.ndarray


def _cached_file(url: str, path: Path) -> Path:
    if path.is_file():
        return path

    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as temp:
        temp_path = Path(temp.name)

    try:
        with urlopen(url, timeout=60) as response, temp_path.open("wb") as output:
            copyfileobj(response, output)
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)

    return path


def load_pendigits() -> DatasetSplit:
    path = _cached_file(PENDIGITS_URL, RAW_DATA / "pendigits.zip")
    column_names = [*PEN_FEATURES, "digit"]
    with ZipFile(path) as archive:
        with archive.open("pendigits.tra") as source:
            train = pd.read_csv(source, header=None, names=column_names)
        with archive.open("pendigits.tes") as source:
            test = pd.read_csv(source, header=None, names=column_names)

    return DatasetSplit(
        X_train=train[PEN_FEATURES],
        X_test=test[PEN_FEATURES],
        y_train=train["digit"].to_numpy(),
        y_test=test["digit"].to_numpy(),
    )


def load_taxi() -> DatasetSplit:
    path = _cached_file(TAXI_URL, RAW_DATA / "yellow_tripdata_2025-01.parquet")
    trips = pd.read_parquet(
        path,
        columns=[
            "tpep_pickup_datetime",
            "tpep_dropoff_datetime",
            "PULocationID",
            "DOLocationID",
        ],
    ).rename(
        columns={
            "tpep_pickup_datetime": "pickup_at",
            "tpep_dropoff_datetime": "dropoff_at",
            "PULocationID": "pickup_zone",
            "DOLocationID": "dropoff_zone",
        }
    )
    pickup_at = trips["pickup_at"]
    duration = (trips["dropoff_at"] - pickup_at).dt.total_seconds() / 60
    valid = (
        pickup_at.ge(TAXI_START)
        & pickup_at.lt(TAXI_END)
        & duration.between(1, TAXI_MAX_DURATION.total_seconds() / 60)
        & trips["pickup_zone"].between(1, 263)
        & trips["dropoff_zone"].between(1, 263)
    )
    trips = trips.loc[valid, ["pickup_at", *TAXI_ZONE_FEATURES]].assign(
        duration_min=duration[valid]
    )

    train = (
        trips.loc[trips["pickup_at"] < TAXI_CUTOFF - TAXI_MAX_DURATION]
        .sample(n=TAXI_TRAIN_SIZE, random_state=RANDOM_STATE)
        .sort_values("pickup_at", kind="stable")
        .reset_index(drop=True)
    )
    test = (
        trips.loc[trips["pickup_at"] >= TAXI_CUTOFF]
        .sample(n=TAXI_TEST_SIZE, random_state=RANDOM_STATE)
        .sort_values("pickup_at", kind="stable")
        .reset_index(drop=True)
    )

    def features(sample: pd.DataFrame) -> pd.DataFrame:
        timestamp = sample["pickup_at"]
        return sample[["pickup_at", *TAXI_ZONE_FEATURES]].assign(
            pickup_hour=(timestamp - timestamp.dt.normalize()).dt.total_seconds() / 3600,
            pickup_weekday=timestamp.dt.dayofweek,
        )

    return DatasetSplit(
        X_train=features(train),
        X_test=features(test),
        y_train=train["duration_min"].to_numpy(),
        y_test=test["duration_min"].to_numpy(),
    )


def taxi_cv_splits(X: pd.DataFrame, n_splits: int = 3) -> list[tuple[np.ndarray, np.ndarray]]:
    dates = X["pickup_at"].dt.normalize().to_numpy()
    days = np.unique(dates)
    splits = []
    for train_days, validation_days in TimeSeriesSplit(n_splits=n_splits).split(days):
        validation_start = pd.Timestamp(days[validation_days[0]])
        known_outcomes = X["pickup_at"].lt(validation_start - TAXI_MAX_DURATION)
        train = np.flatnonzero(np.isin(dates, days[train_days]) & known_outcomes.to_numpy())
        validation = np.flatnonzero(np.isin(dates, days[validation_days]))
        splits.append((train, validation))
    return splits
