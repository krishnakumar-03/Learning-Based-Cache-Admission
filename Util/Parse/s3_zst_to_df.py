#!/usr/bin/env python3
import boto3
import botocore
import zstandard as zstd
import struct
import pandas as pd
import random
from typing import Tuple, List


def pull_to_dataframe(key, bucket_name="cache-datasets", limit=None):
    """
    Pull binary dataset from S3, decompress, and return as pandas DataFrame.

    Args:
        key (str): S3 key of the dataset file.
        bucket_name (str): S3 bucket name (default: "cache-datasets").
        limit (int or None): Maximum number of rows to read. If None, read all.

    Returns:
        pd.DataFrame: DataFrame with columns based on oracleGeneral
    """
    s3 = boto3.client(
        "s3",
        config=botocore.client.Config(signature_version=botocore.UNSIGNED)
    )
    response = s3.get_object(Bucket=bucket_name, Key=key)

    dctx = zstd.ZstdDecompressor()
    reader = dctx.stream_reader(response["Body"])
    record_struct = struct.Struct("<I Q I q")
    record_size = record_struct.size
    buffer, rows = b"", []

    while True:
        if limit is not None and len(rows) >= limit:
            break

        chunk = reader.read(16384)
        if not chunk:
            break
        buffer += chunk

        while len(buffer) >= record_size:
            record = buffer[:record_size]
            buffer = buffer[record_size:]
            ts, obj_id, obj_size, nav = record_struct.unpack(record)
            rows.append((ts, obj_id, obj_size, nav))

    if buffer:
        raise ValueError("Incomplete record left in buffer")

    columns = ["timestamp", "obj_id", "obj_size", "next_access_vtime"]
    df = pd.DataFrame(rows, columns=columns)
    return df


def get_train_test_split(
    prefix: str,
    bucket: str = "cache-datasets",
    test_ratio: float = 0.2,
    seed: int = 42,
) -> Tuple[List[str], List[str]]:
    s3 = boto3.client(
        "s3",
        config=botocore.client.Config(signature_version=botocore.UNSIGNED)
    )
    paginator = s3.get_paginator('list_objects_v2')

    keys = []
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        if 'Contents' in page:
            keys.extend(obj['Key'] for obj in page['Contents'])

    if not keys:
        raise ValueError(f"No objects found in s3://{bucket}/{prefix}")

    random.seed(seed)
    random.shuffle(keys)

    # Compute split point
    split_idx = int(len(keys) * (1 - test_ratio))
    train_keys = keys[:split_idx]
    test_keys = keys[split_idx:]

    return train_keys, test_keys
