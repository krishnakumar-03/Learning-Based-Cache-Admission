#!/usr/bin/env python3
import libcachesim as lcs
import botocore
import boto3
import csv
import sys

# import logging
# logging.basicConfig(level=logging.DEBUG)

bucket_name = "cache-datasets"
prefix = f"cache_dataset_oracleGeneral/{sys.argv[1]}"
output_csv = f"{sys.argv[1]}-wss.csv"

s3 = boto3.client(
    "s3",
    config=botocore.client.Config(signature_version=botocore.UNSIGNED)
)
response = s3.list_objects_v2(Bucket=bucket_name, Prefix=prefix)

'''
Obtains the WSS and RWSS of every single trace in the provided directory
within the s3 cache-datasets bucket. Writes all results to a single CSV.
'''
with open(output_csv, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([
        "trace_name",
        "unique_objects",
        "total_size_bytes",
        "total_size_GiB",
        "reuse_unique_objects",
        "reuse_total_size_bytes",
        "reuse_total_size_GiB"
    ])

    for obj in response.get("Contents", []):
        key = obj["Key"]
        if not key.endswith(".zst"):
            continue

        trace_name = key.split("/")[-1]
        reader = lcs.TraceReader(
            trace=f"s3://{bucket_name}/{key}",
            trace_type=lcs.TraceType.ORACLE_GENERAL_TRACE,
            reader_init_params=lcs.ReaderInitParam(ignore_obj_size=False)
        )

        seen = set()
        reused = set()
        size_map = {}
        total_size = 0

        for req in reader:
            oid = req.obj_id
            size_map.setdefault(oid, req.obj_size)

            if oid in seen:
                reused.add(oid)
            else:
                seen.add(oid)
                total_size += req.obj_size

        # Track how much unique data is accessed during the trace
        unique_objects = len(seen)
        total_size_GiB = total_size / (1024 ** 3)

        # Track how much of the WSS is re-used at least once
        reuse_unique_objects = len(reused)
        reuse_total_size = sum(size_map[oid] for oid in reused)
        reuse_total_size_GiB = reuse_total_size / (1024 ** 3)

        writer.writerow([
            trace_name,
            unique_objects,
            total_size,
            f"{total_size_GiB:.3f}",
            reuse_unique_objects,
            reuse_total_size,
            f"{reuse_total_size_GiB:.3f}"
        ])
        print(
            f"Done: {trace_name} | "
            f"WSS={unique_objects:,} ({total_size_GiB:.3f} GiB) | "
            f"Reuse={reuse_unique_objects:,} ({reuse_total_size_GiB:.3f} GiB)"
        )
