from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from ult_nilm.data.preprocessing import (
    _load_dataset,
    get_scaler,
    resolve_appliance_column,
)


def build_seq2point_dataset(
    houses: list[int],
    test_houses: list[int],
    dataset: str,
    test_dataset: str,
    device: str,
    device_test: str,
    w: int,
    nas: str = "drop",
    ds: int = 1,
    dataset_path: str = ".",
    standardize: bool = True,
    standardize_type: Literal["minmax", "standard", "robust"] = "standard",
    standardize_args: dict | None = None,
    use_uni_scaler: bool = False,
    specify_scaler: StandardScaler | None = None,
    specify_test_scaler: StandardScaler | None = None,
    limit_samples: int = -1,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray | None,
    np.ndarray | None,
    pd.DataFrame,
    pd.DataFrame | None,
    StandardScaler | None,
    StandardScaler | None,
]:
    df_device = _load_dataset(dataset, houses, ds, nas, dataset_path)
    device_col = resolve_appliance_column(device, df_device.columns)
    if device_col is None:
        raise KeyError(
            f"appliance '{device}' not found in {dataset} houses {houses}; "
            f"available columns: {sorted(df_device.columns)}"
        )
    df_device = df_device.rename(columns={"main": "power", device_col: device})[
        ["power", device]
    ].dropna()

    if standardize:
        scaler = specify_scaler or get_scaler(standardize_type, standardize_args)
        if specify_scaler is None:
            df_device["power"] = scaler.fit_transform(
                df_device["power"].values.reshape(-1, 1)
            ).reshape(-1)
        else:
            df_device["power"] = scaler.transform(df_device["power"].values.reshape(-1, 1)).reshape(
                -1
            )
        df_device[device] = scaler.transform(df_device[device].values.reshape(-1, 1)).reshape(-1)
    else:
        scaler = None

    if limit_samples > 0:
        df_device = df_device.head(limit_samples)

    power = np.pad(df_device["power"], w // 2, mode="constant", constant_values=0)
    device_power = np.pad(df_device[device], w // 2, mode="constant", constant_values=0)

    x = np.lib.stride_tricks.as_strided(
        power,
        shape=(len(power) - w + 1, w),
        strides=(power.strides[0], power.strides[0]),
    )
    y = np.zeros(len(df_device))
    for i in range(len(y)):
        y[i] = device_power[i + w // 2]

    x_test = y_test = df_device_test = test_scaler = None
    if test_houses:
        df_device_test = _load_dataset(test_dataset, test_houses, ds, nas, dataset_path)
        device_test_col = resolve_appliance_column(device_test, df_device_test.columns)
        if device_test_col is None:
            raise KeyError(
                f"appliance '{device_test}' not found in {test_dataset} houses {test_houses}; "
                f"available columns: {sorted(df_device_test.columns)}"
            )
        df_device_test = df_device_test.rename(
            columns={"main": "power", device_test_col: device_test}
        )[["power", device_test]].dropna()
        if limit_samples > 0:
            df_device_test = df_device_test.head(limit_samples)

        if standardize:
            test_scaler = scaler
            if not use_uni_scaler:
                if specify_test_scaler is None:
                    test_scaler = get_scaler(standardize_type, standardize_args).fit(
                        df_device_test["power"].values.reshape(-1, 1)
                    )
                else:
                    test_scaler = specify_test_scaler
            df_device_test["power"] = test_scaler.transform(
                df_device_test["power"].values.reshape(-1, 1)
            ).reshape(-1)
            df_device_test[device_test] = test_scaler.transform(
                df_device_test[device_test].values.reshape(-1, 1)
            ).reshape(-1)

        power_test = np.pad(df_device_test["power"], w // 2, mode="constant", constant_values=0)
        device_power_test = np.pad(
            df_device_test[device_test], w // 2, mode="constant", constant_values=0
        )

        x_test = np.lib.stride_tricks.as_strided(
            power_test,
            shape=(len(power_test) - w + 1, w),
            strides=(power_test.strides[0], power_test.strides[0]),
        )
        y_test = np.zeros(len(df_device_test))
        for i in range(len(y_test)):
            y_test[i] = device_power_test[i + w // 2]

        if x.shape[0] > y.shape[0]:
            x = x[: y.shape[0], :]
        if x_test.shape[0] > y_test.shape[0]:
            x_test = x_test[: y_test.shape[0], :]

    return x, y, x_test, y_test, df_device, df_device_test, scaler, test_scaler
