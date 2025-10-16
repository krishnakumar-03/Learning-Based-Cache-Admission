#!/usr/bin/env python3
import pandas as pd
import numpy as np

def add_features(df: pd.DataFrame):
    df["logical_timestamp"] = range(len(df))


    '''
    Exploring temporal locality
    '''

    # Using the column added above, we can easily compute time since last access
    df["time_since_last_access"] = df["logical_timestamp"] - df.groupby("obj_id")["logical_timestamp"].shift(1)

    # There are downsides to admitting large objects, by scaling this feature logarithmically than
    # we can have a feature that raises the costs of larger items less dramatically than linear
    df["log_obj_size"] = np.log1p(df["obj_size"]) # FEATURE


    '''
    Exploring access pattern stability
    '''

    df["prev_access_1"] = df.groupby("obj_id")["logical_timestamp"].shift(1)
    df["prev_access_2"] = df.groupby("obj_id")["logical_timestamp"].shift(2)
    df["prev_access_3"] = df.groupby("obj_id")["logical_timestamp"].shift(3)
    df["mean_interarrival_time"] = ((df["prev_access_1"] - df["prev_access_2"]) + (df["prev_access_2"] - df["prev_access_3"])) / 2 # FEATURE


    '''
    Exploring spacial locality
    '''

    bucket_size = (1024 * 256) # 256 KB
    df["obj_bucket"] = df["obj_id"] & ~(bucket_size - 1)

    # Time since an object in this bucket was last accessed
    df["time_since_last_bucket_access"] = df["logical_timestamp"] - df.groupby("obj_bucket")["logical_timestamp"].shift(1) # FEATURE


    '''
    Miscilaneous global features
    '''

    df["steady_state"] = df.index / len(df) # FEATURE


def add_labels(df: pd.DataFrame):

    # Time until next access, with respect to logical timestamp
    df["time_until_next_access"] = df.groupby("obj_id")["logical_timestamp"].shift(-1) - df["logical_timestamp"]

    # If we want to define our own custom loss criterion, we can take the inverse logarithm to have
    # an object decays in value the longer it takes to re-accessed it
    df["reuse_score"] = np.log1p(df["time_until_next_access"])
