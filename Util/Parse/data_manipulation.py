#!/usr/bin/env python3
from collections import deque, defaultdict
import pandas as pd
import numpy as np

def add_features(df: pd.DataFrame, window_size: int = 1000):
    df["logical_timestamp"] = range(len(df))

    ''' Low time since last access to contibutes to temporal locality '''
    df["time_since_last_access"] = df["logical_timestamp"] - df.groupby("obj_id")["logical_timestamp"].shift(1)

    ''' High access frequency also contributes to temporal locality '''
    access_frequency = np.zeros(len(df), dtype=np.float32)
    last_indices = defaultdict(deque)
    for i, obj in enumerate(df["obj_id"].values):
        dq = last_indices[obj]
        access_frequency[i] = len(dq) / window_size
        dq.append(i)
        if len(dq) > window_size:
            dq.popleft()
    df["access_frequency"] = access_frequency


def add_labels(df: pd.DataFrame, window_size: int = 1000):
    df["time_until_next_access"] = df.groupby("obj_id")["logical_timestamp"].shift(-1) - df["logical_timestamp"]

    ''' Reused within next K requests '''
    df["reused_within_k_reqs"] = (df["time_until_next_access"] <= window_size).astype(int)
