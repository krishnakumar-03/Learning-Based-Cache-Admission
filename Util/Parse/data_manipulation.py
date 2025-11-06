#!/usr/bin/env python3
from collections import deque, defaultdict
from torch.utils.data import Dataset
import pandas as pd
import numpy as np
import torch
import math


class CacheDataset(Dataset):

    def __init__(self, df, seq_len=32, normalize_labels=True):
        df = df.sort_values("timestamp").reset_index(drop=True)
        df["label"] = (df["reuse_score"] > 0).astype(np.float32)
        if normalize_labels:
            self.label_min = df["reuse_score"].min()
            self.label_max = df["reuse_score"].max()
            df["label"] = (df["reuse_score"] - self.label_min) / \
                (self.label_max - self.label_min)
        else:
            df["label"] = df["reuse_score"]

        # Store columns as numpy arrays
        self.ts = df["timestamp"].to_numpy(np.float32)
        self.obj_id = df["obj_id"].to_numpy(np.int64)
        self.size = df["obj_size"].to_numpy(np.float32)
        self.time_since_last_access = df["time_since_last_access"].to_numpy(
            np.float32)
        self.access_frequency = df["access_frequency"].to_numpy(np.float32)
        self.time_since_last_bucket_access = df["time_since_last_bucket_access"].to_numpy(
            np.float32)
        self.label = df["label"].to_numpy(np.float32)

        self.seq_len = seq_len

        # Map object IDs to integer indices for embedding
        unique_obj_ids = df["obj_id"].unique()
        self.id_map = {oid: i + 1 for i, oid in enumerate(unique_obj_ids)}
        self.vocab_size = len(self.id_map) + 1

    def __len__(self):
        return len(self.ts)

    def __getitem__(self, idx):
        start = max(0, idx - self.seq_len + 1)
        end = idx + 1
        pad = self.seq_len - (end - start)

        # Object ID sequence (with padding)
        seq_ids = [0] * pad + [self.id_map[o] for o in self.obj_id[start:end]]

        # Delta time (log-normalized)
        seq_dt = [0.0] * pad
        for i in range(start, end):
            if i == start:
                seq_dt.append(0.0)
            else:
                seq_dt.append(float(self.ts[i] - self.ts[i - 1]))
        seq_dt = np.array(seq_dt, dtype=np.float32)
        seq_dt = np.log1p(seq_dt) / 10.0

        # Other scalar features (all padded to seq_len)
        seq_size = [0.0] * pad + [math.log1p(s) / 20.0 for s in self.size[start:end]]
        seq_tsl = [0.0] * pad + [math.log1p(t) / 10.0 for t in self.time_since_last_access[start:end]]
        # clamp high values
        seq_freq = [0.0] * pad + [min(f, 1.0) for f in self.access_frequency[start:end]]
        seq_tsb = [0.0] * pad + [math.log1p(b) / 10.0 for b in self.time_since_last_bucket_access[start:end]]

        # Stack scalars into (seq_len, 5)
        scalars = np.stack([seq_dt, seq_size, seq_tsl, seq_freq, seq_tsb], axis=-1).astype(np.float32)
        return (
            torch.tensor(seq_ids, dtype=torch.long),
            torch.tensor(scalars, dtype=torch.float32),
            torch.tensor(self.label[idx], dtype=torch.float32))


def add_features(df: pd.DataFrame, window_size: int = 1000):
    df["logical_timestamp"] = range(len(df))

    ''' Low time since last access to contibutes to temporal locality '''
    df["time_since_last_access"] = df["logical_timestamp"] - \
        df.groupby("obj_id")["logical_timestamp"].shift(1)

    ''' Spatial locality based on bucket access time'''
    bucket_size = (1024 ** 2) * 8  # 16 MB
    df["obj_bucket"] = df["obj_id"] & ~(bucket_size - 1)
    df["time_since_last_bucket_access"] = df["logical_timestamp"] - \
        df.groupby("obj_bucket")["logical_timestamp"].shift(1)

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


def add_labels(df: pd.DataFrame):
    df["time_until_next_access"] = df.groupby(
        "obj_id")["logical_timestamp"].shift(-1) - df["logical_timestamp"]

    ''' Inverse log of next access time '''
    df["reuse_score"] = np.where(
        # Infinity if never touched again
        df["time_until_next_access"] == -1, np.inf,
        # Inverse log if re-accessed again
        1 / np.log1p(df["time_until_next_access"]))
