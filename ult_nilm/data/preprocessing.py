from __future__ import annotations

import glob
import os
from typing import Literal

import pandas as pd
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

                                                                              
APPLIANCE_COLUMNS: dict[str, list[str]] = {
    "fridge": ["fridge", "fridge_freezer", "freezer"],
    "washing_machine": ["washing_machine", "washer_dryer", "washing machine", "washer dryer"],
    "dishwasher": ["dish_washer", "dishwaser", "dishwasher", "dish washer"],
    "microwave": ["microwave"],
}


def resolve_appliance_column(canonical: str, columns) -> str | None:
    variants = APPLIANCE_COLUMNS.get(canonical, [canonical])
    cols = set(columns)
    for variant in variants:
        if variant in cols:
            return variant
    return canonical if canonical in cols else None


def _downsample(house: pd.DataFrame, dataset: str, frequency: int = 10) -> pd.DataFrame:
    if dataset == "redd":
        house = house.copy()
        house.index = pd.to_timedelta(house["time"], unit="s")
        house = house.drop(columns=["time"])
        house_dsed = house.resample(f"{frequency}S").mean().dropna()
    elif dataset == "ukdale":
        house_dsed = house.resample(f"{frequency}S").mean().dropna()
    else:
        raise ValueError(f"unsupported dataset: {dataset}")

    if len(house_dsed) % 2 != 0:
        house_dsed = house_dsed.iloc[:-1]
    return house_dsed


def get_scaler(
    standardize_type: Literal["minmax", "standard", "robust"],
    standardize_args: dict | None = None,
):
    args = standardize_args or {}
    if standardize_type == "minmax":
        return MinMaxScaler(**args)
    if standardize_type == "standard":
        return StandardScaler(**args)
    if standardize_type == "robust":
        return RobustScaler(**args)
    raise ValueError(f"unsupported scaler: {standardize_type}")


def _redd_segment_files(dataset_path: str, house: int) -> list[str]:
    redd_dir = os.path.join(dataset_path, "redd")
    exact = os.path.join(redd_dir, f"house_{house}.csv")
    if os.path.isfile(exact):
        return [exact]
    files = []
    for path in glob.glob(os.path.join(redd_dir, "house_*.csv")):
        stem = os.path.basename(path)[len("house_") : -len(".csv")]
        if stem.isdigit() and stem[0] == str(house):
            files.append(path)
    return sorted(files, key=lambda p: int(os.path.basename(p)[len("house_") : -len(".csv")]))


def process_redd(houses: list[int], ds: int, nas: str, dataset_path: str) -> pd.DataFrame:
    house_dfs: list[pd.DataFrame] = []
    all_columns: set[str] = set()

    for house in houses:
        for path in _redd_segment_files(dataset_path, house):
            seg = pd.read_csv(path)
            if seg.columns[0] == "Unnamed: 0":
                seg = seg.rename(columns={"Unnamed: 0": "time"})
            if ds > 3:
                seg = _downsample(seg, frequency=ds, dataset="redd").reset_index(drop=True)
            elif nas == "interpolate":
                seg = seg.interpolate(method="linear", limit=120)
            elif nas == "drop":
                seg = seg.dropna()
            seg = seg.dropna()
            if not seg.empty:
                house_dfs.append(seg)
                all_columns.update(seg.columns)

    if not house_dfs:
        raise FileNotFoundError(
            f"no REDD segment files found for houses {houses} under {dataset_path}/redd"
        )

    for idx, house_df in enumerate(house_dfs):
        for col in all_columns - set(house_df.columns):
            house_df[col] = 0
        house_dfs[idx] = house_df

    return pd.concat(house_dfs, ignore_index=True)


def process_ukdale(houses: list[int], ds: int, dataset_path: str) -> pd.DataFrame:
    house_dfs: list[pd.DataFrame] = []
    all_columns: set[str] = set()

    for i in houses:
        house = pd.read_feather(os.path.join(dataset_path, "ukdale", f"building_{i}.feather"))
        if "mains" in house.columns:
            house = house.rename(columns={"mains": "main"})
        if ds > 6:
            house = _downsample(house, frequency=ds, dataset="ukdale").reset_index(drop=True)
        house_dfs.append(house)
        all_columns.update(house.columns)

    for idx, house_df in enumerate(house_dfs):
        for col in all_columns - set(house_df.columns):
            house_df[col] = 0
        house_dfs[idx] = house_df

    return pd.concat(house_dfs, ignore_index=True)


def _load_dataset(
    dataset: str, houses: list[int], ds: int, nas: str, dataset_path: str
) -> pd.DataFrame:
    if dataset == "redd":
        return process_redd(houses, ds, nas, dataset_path)
    if dataset == "ukdale":
        return process_ukdale(houses, ds, dataset_path)
    raise ValueError(f"unsupported dataset: {dataset}")
