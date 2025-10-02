#!/usr/bin/env python3
import boto3
import botocore
import zstandard as zstd
import struct
import csv
import sys

'''
A utility script for pulling traces, decompressing them, and converting them
into an easy to use CSV format from the cacheMon datasets repository:
 - https://github.com/cacheMon/cache_dataset
'''


def pull_and_write_csv(bucket_name, key, csv_path):
    s3 = boto3.client(
        "s3",
        config=botocore.client.Config(signature_version=botocore.UNSIGNED)
    )
    response = s3.get_object(Bucket=bucket_name, Key=key)

    dctx = zstd.ZstdDecompressor()
    reader = dctx.stream_reader(response["Body"])
    record_struct = struct.Struct("<I Q I q")
    record_size = record_struct.size

    with open(csv_path, "w", newline="") as f_out:
        writer = csv.writer(f_out)
        writer.writerow([
            "timestamp",
            "obj_id",
            "obj_size",
            "next_access_vtime"])

        # Read in chunks, buffer until we have full records
        buffer = b""
        while True:
            chunk = reader.read(16384)
            if not chunk:
                break
            buffer += chunk

            while len(buffer) >= record_size:
                record = buffer[:record_size]
                buffer = buffer[record_size:]
                ts, id, size, nav = record_struct.unpack(record)
                writer.writerow([ts, id, size, nav])
        if buffer:
            raise ValueError("Incomplete record left in buffer")
    print(f"CSV written to {csv_path}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(f"Usage: {sys.argv[0]}, <s3_key> <output_file>")
        exit(1)

    key, output = sys.argv[1], sys.argv[2]
    pull_and_write_csv("cache-datasets", key, output)
