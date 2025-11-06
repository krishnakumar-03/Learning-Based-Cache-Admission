## run_simulations.py
Used to collect results from various cache sizes for our baselines.
- Define a new cache configuration as follows
```py
def bloomfilter_admissioner(cache_size: int):
    admissioner = lcs.BloomFilterAdmissioner()
    return lcs.LRU(admissioner=admissioner,
                   cache_size=cache_size)
```
- Update the main loop to invoke the new configuration function
```py
miss_ratios = run_simulations(uri, wss, bloomfilter_admissioner)
```
- Run the script providing the metadata csv to get the WSS for each trace

## run_proposed_admissioner.py
This script runs our models, and is much slower due to model inference. We suggest using gnu parallel.
- You can start a round of simulations using one of the provided jobfiles to parallelize
```bash
parallel -k --jobs 4 --eta < /path/to/jobfiles/alibaba_lstm.txt | tee results.txt
```
