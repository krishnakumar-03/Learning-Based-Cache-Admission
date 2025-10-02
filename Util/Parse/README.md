## Trace Conversion

#### Step 1: Make virtual environment (Optional)
You could alternatively just install the pip packages globally, otherwise run the following:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

#### Step 2: Select a trace for conversion
The script requires the `key` of an S3 object from the one of the s3 buckets coming from the following repository:
- https://github.com/cacheMon/cache_dataset?tab=readme-ov-file#alibaba-cloud-ebs-traces

As an example, I will be using Alibaba Block trace **395**, as shown below:
- <img width="622" height="221" alt="image" src="https://github.com/user-attachments/assets/8055c0d9-bbc2-4452-9d1c-66e84e7de40e" />

So my full key will be as follows:
```
cache_dataset_oracleGeneral/2020_alibabaBlock/alibabaBlock_395.oracleGeneral.zst
```

#### Step 3: Download and convert the trace
This is done using `s3_zst_to_csv.py`, and is as simple as passing the key from step 2 and an output csv path:
```bash
python3 s3_zst_to_csv.py cache_dataset_oracleGeneral/2020_alibabaBlock/alibabaBlock_395.oracleGeneral.zst dev_395.csv
```

The resulting csv will be written to the path you provide and will look something like this:
```csv
timestamp,obj_id,obj_size,next_access_vtime
1577808001,4343079560044544,4096,21
1577808001,4343090503843840,53248,534790
1577808001,4343090503897088,4096,261981
1577808001,4343092013129728,8192,1860613
1577808001,4343092013133824,4096,56
1577808001,4343090503901184,32768,1484605
1577808001,4343090503933952,4096,1007477
1577808001,4343090858401792,8192,-1
1577808001,4343090858409984,4096,13

```

This may or may not take a long time, it depends on the size of the trace

#### Step 4: Use csv as a pandas DF
Once the conversion is complete, it can be used as a regular pandas dataframe:
```
Python 3.13.7 (main, Aug 15 2025, 12:34:02) [GCC 15.2.1 20250813] on linux
Type "help", "copyright", "credits" or "license" for more information.
>>> import pandas as pd
>>> df = pd.read_csv('dev_395.csv')
>>> print(df)
           timestamp            obj_id  obj_size  next_access_vtime
0         1577808001  4343079560044544      4096                 21
1         1577808001  4343090503843840     53248             534790
2         1577808001  4343090503897088      4096             261981
3         1577808001  4343092013129728      8192            1860613
4         1577808001  4343092013133824      4096                 56
...              ...               ...       ...                ...
11815275  1580486391  4343095379214336      4096                 -1
11815276  1580486392  4343090492801024     24576                 -1
11815277  1580486392  4343090492825600      4096                 -1
11815278  1580486396  4343096983011328      4096                 -1
11815279  1580486396  4343097088413696     16384                 -1

[11815280 rows x 4 columns]
>>>
```
