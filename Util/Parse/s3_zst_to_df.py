#!/usr/bin/env python3
import boto3
import botocore
import zstandard as zstd
import struct
import pandas as pd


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
