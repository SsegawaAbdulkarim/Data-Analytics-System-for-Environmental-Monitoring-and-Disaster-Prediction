# Big Data Analytics System for Environmental Monitoring & Disaster Prediction  (CAI 7200 Question 2 / CAI 7202 Capstone)

All data is **synthetic** (a simulated 30-station river basin, 2 years of hourly data); no real or confidential data is used.

## Contents
| File | Purpose |
|---|---|
| `generate_data.py` | Simulates stations (GIS), hourly weather / soil / river data (526k rows), weekly satellite NDVI, and injected sensor faults (ground truth) |
| `analytics.py` | Pipeline: data quality, fault/anomaly detection, SQL analytics, drought + Nesterov wildfire indices, flood ML (LogReg / RF / HistGB), explainability, streaming-vs-batch alert simulation |
| `spark_analytics.py` | **PySpark** version: DataFrames, Spark SQL, window-function anomaly detection, MLlib models, Structured Streaming from Kafka |
| `streaming_producer.py` | Replays readings into a Kafka topic to simulate IoT telemetry |
| `sql/queries.sql` | Shared SQL (SQLite + Spark SQL) |
| `mongo_schema_example.js`, `cassandra_schema.cql` | NoSQL serving / time-series schema designs |
| `outputs/` | Result tables, `run_log.txt`, `summary.json` |
| `data/` | `sample_readings.csv`, `stations.csv` (full data is re-created by `generate_data.py`, ~30 MB) |

## How to run
```bash
pip install -r requirements.txt
python generate_data.py          # ~5 s
python analytics.py              # ~25 s ;  HORIZON_H=6 python analytics.py  changes the warning horizon
spark-submit --master "local[*]" spark_analytics.py --data data
# optional live demo: start Kafka (localhost:9092), create topic river_readings, run streaming_producer.py,
# then uncomment start_stream() at the bottom of spark_analytics.py
```

## Note on verification
Reported numbers come from the pandas/SQLite/scikit-learn run (`outputs/run_log.txt`). Spark was not available in the authoring sandbox:
`spark_analytics.py` was syntax-checked only - run it on your machine to reproduce the results in Spark.
