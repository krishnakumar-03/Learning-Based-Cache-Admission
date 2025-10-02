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
This is done using `convert.py`, and is as simple as passing the key from step 2 and an output csv path:
- <img width="1514" height="451" alt="image" src="https://github.com/user-attachments/assets/922617c9-d0cf-49f7-9b3c-682bc602f653" />

Here is the command I used so you can `Ctrl+C` + `Ctrl+V` it for convenience:
```bash
python3 convert.py cache_dataset_oracleGeneral/2020_alibabaBlock/alibabaBlock_395.oracleGeneral.zst dev_395.csv
```

This may or may not take a long time, it depends on the size of the trace
