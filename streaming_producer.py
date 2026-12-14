"""streaming_producer.py - replays readings.csv into Kafka topic 'river_readings' to simulate live IoT telemetry.
pip install kafka-python ; needs a broker on localhost:9092 (see README).  Speed-up factor makes 1 h of data = 1 s."""
import csv, json, time, sys
from kafka import KafkaProducer
p = KafkaProducer(bootstrap_servers="localhost:9092", value_serializer=lambda v: json.dumps(v).encode())
stage = {r["station_id"]: float(r["flood_stage_m"]) for r in csv.DictReader(open("data/stations.csv"))}
last = None
for r in csv.DictReader(open("data/readings.csv")):
    if r["timestamp"] < "2025-07-01": continue
    if last and r["timestamp"] != last: time.sleep(1.0); p.flush()
    last = r["timestamp"]
    p.send("river_readings", {"station_id": r["station_id"], "timestamp": r["timestamp"], "rainfall_mm": float(r["rainfall_mm"] or 0),
                              "river_level_m": float(r["river_level_m"] or "nan"), "flood_stage_m": stage[r["station_id"]]})
