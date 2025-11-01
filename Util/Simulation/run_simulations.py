#!/usr/bin/env python3
import libcachesim as lcs
import pandas as pd
import traceback
import botocore
import boto3
import sys
import os


'''

These functions will specify how we create the caches for running our
baselines and comparative studies.

'''


def s3fifo_no_admissioner(cache_size: int):
    return lcs.S3FIFO(cache_size=cache_size)


def adapt_size_admissioner(cache_size: int):
    admissioner = lcs.SizeProbabilisticAdmissioner()
    return lcs.LRU(admissioner=admissioner,
                   cache_size=cache_size)


def size_prob_admissioner(cache_size: int):
    admissioner = lcs.SizeProbabilisticAdmissioner()
    return lcs.LRU(admissioner=admissioner,
                   cache_size=cache_size)


def size_admissioner(cache_size: int):
    admissioner = lcs.SizeAdmissioner()
    return lcs.LRU(admissioner=admissioner,
                   cache_size=cache_size)


def prob_admissioner(cache_size: int):
    admissioner = lcs.ProbAdmissioner()
    return lcs.LRU(admissioner=admissioner,
                   cache_size=cache_size)


def bloomfilter_admissioner(cache_size: int):
    admissioner = lcs.BloomFilterAdmissioner()
    return lcs.LRU(admissioner=admissioner,
                   cache_size=cache_size)


def no_admissioner(cache_size: int):
    return lcs.LRU(cache_size=cache_size)


# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ #

'''

For running the simulations themselves at varying cache sizes.

'''


def run_simulations(uri, wss, mk_cache):
    ret = dict()

    # We will run all workloads at the following percentages of the WSS
    for percent in [0.25, 0.50, 0.75, 1.00]:
        cache_size = int(percent * wss)

        reader = lcs.TraceReader(trace=uri,
            trace_type=lcs.TraceType.ORACLE_GENERAL_TRACE,
            reader_init_params=lcs.ReaderInitParam(ignore_obj_size=False))
        cache = mk_cache(cache_size)

        # Process the trace, keep track of the request miss ratio (bytes)
        _, byte_miss_ratio = cache.process_trace(reader)
        ret[percent] = byte_miss_ratio

        # This thing is being stupid and leaving fds open, so close them. It
        # is hacky but it gets the job done for now.
        for fd in range(3, 4096):
            try:
                os.close(fd)
            except OSError:
                pass  # Fuck it lmao

    # We utilize the byte miss ratio to acknowledge the fact that cache misses
    # on larger objects are technically more costly
    return ret


# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ #

''' Specify the trace metadata csv and output csv paths '''
trace_meta = pd.read_csv(f'{sys.argv[1]}-meta.csv')
output_csv = f'{sys.argv[1]}-results.csv'


''' Establish connection to S3 '''
prefix = f"cache_dataset_oracleGeneral/{sys.argv[1]}"
bucket_name = "cache-datasets"
s3 = boto3.client(
    "s3",
    config=botocore.client.Config(signature_version=botocore.UNSIGNED)
)
response = s3.list_objects_v2(Bucket=bucket_name, Prefix=prefix)


''' Walk through all traces, run each one if the metadata exists '''
results = dict()
for obj in response.get("Contents", []):
    key = obj["Key"]
    if not key.endswith(".zst"):
        continue

    trace_name = key.split("/")[-1]
    if not (trace_meta['trace_name'] == trace_name).any():
        continue

    try:
        wss = trace_meta.loc[trace_meta['trace_name'] == trace_name, 'total_size_bytes'].iloc[0]
        uri = f's3://{bucket_name}/{key}'
        print(f'Processing: {key} -> {trace_name}')

        # Run simulation here, replace no_admissioner to run a different round
        # of simulations with a different configuration
        miss_ratios = run_simulations(uri, wss, no_admissioner)
        results[trace_name] = miss_ratios
        print(f' - done: {miss_ratios}')

    except Exception as e:
        print(f'❌ Error processing {trace_name}: {e}')
        traceback.print_exc()
        results[trace_name] = None

    df = pd.DataFrame(results).T
    df.to_csv(output_csv)
