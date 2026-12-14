"""
spark_analytics.py - PySpark implementation for the environmental monitoring system.
Run:  spark-submit --master "local[*]" --packages org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.1 spark_analytics.py --data data
Covers: schema-on-read ingestion, cleaning, DataFrame + Spark SQL (shared sql/queries.sql), anomaly detection with window
functions, drought & wildfire indicators, MLlib flood-risk model, and Structured Streaming (Kafka -> alerts -> sink).
"""
import argparse, re
from pyspark.sql import SparkSession, functions as F, Window
from pyspark.sql.types import *
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.classification import RandomForestClassifier, GBTClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator

ap = argparse.ArgumentParser(); ap.add_argument("--data", default="data"); ap.add_argument("--out", default="outputs/spark"); a = ap.parse_args()
spark = SparkSession.builder.appName("EnvMonitoring").config("spark.sql.shuffle.partitions", "24").getOrCreate()
spark.sparkContext.setLogLevel("WARN")

# ------------------------------------------------------------ 1. ingest + clean
st = spark.read.csv(f"{a.data}/stations.csv", header=True, inferSchema=True)
raw = spark.read.csv(f"{a.data}/readings.csv", header=True, inferSchema=True).withColumn("timestamp", F.to_timestamp("timestamp"))
w = Window.partitionBy("station_id").orderBy("timestamp")
med5 = F.expr("percentile_approx(river_level_m, 0.5)").over(w.rowsBetween(-2, 2))
rd = (raw.withColumn("rainfall_mm", F.when(F.col("rainfall_mm") < 0, None).otherwise(F.col("rainfall_mm")))   # -999 error code
         .withColumn("lvl_med5", med5)
         .withColumn("spike_flag", F.abs(F.col("river_level_m") - F.col("lvl_med5")) > 2.0)                   # unusual observation
         .withColumn("river_level_m", F.when(F.col("spike_flag"), None).otherwise(F.col("river_level_m")))
         .withColumn("river_level_m", F.last("river_level_m", ignorenulls=True).over(w.rowsBetween(Window.unboundedPreceding, 0)))
         .withColumn("rainfall_mm", F.coalesce("rainfall_mm", F.lit(0.0)))
         .join(F.broadcast(st.select("station_id", "region", "flood_stage_m", "elevation_m", "slope_deg")), "station_id")
         .withColumn("ts", F.date_format("timestamp", "yyyy-MM-dd HH:mm")).withColumn("date", F.to_date("timestamp"))
         .withColumn("month", F.date_format("timestamp", "yyyy-MM")))
rd.write.mode("overwrite").partitionBy("month").parquet(f"{a.out}/curated/readings_parquet")
print("spike readings flagged:", rd.filter("spike_flag").count())

# ------------------------------------------------------------ 2. DataFrame API
rd.filter(F.col("rainfall_mm") >= 40).select("station_id", "region", "ts", "rainfall_mm").orderBy(F.desc("rainfall_mm")).show(10)
(rd.groupBy("region").agg(F.sum("rainfall_mm").alias("rain"), F.max("river_level_m").alias("max_level"),
                          F.avg("temp_c").alias("avg_temp")).orderBy("region").show())
daily = rd.groupBy("station_id", "region", "date").agg(F.sum("rainfall_mm").alias("rain_mm"))
sw = Window.partitionBy("station_id")
unusual = (daily.withColumn("mu", F.avg("rain_mm").over(sw)).withColumn("sd", F.stddev("rain_mm").over(sw))
                .withColumn("z", (F.col("rain_mm") - F.col("mu")) / F.col("sd")).filter("z > 3").orderBy(F.desc("rain_mm")))
unusual.show(10)

# ------------------------------------------------------------ 3. Spark SQL - same file as the SQLite run
rd.createOrReplaceTempView("rd"); daily.createOrReplaceTempView("daily")
for name, q in re.findall(r"-- (Q_\w+)[^\n]*\n(.*?;)", open("sql/queries.sql").read(), re.S):
    print("===", name); spark.sql(q.strip().rstrip(";")).show(10, truncate=False)

# ------------------------------------------------------------ 4. Drought: longest dry spell; Wildfire: Nesterov (UDF-free)
dd = daily.withColumn("dry", (F.col("rain_mm") < 1).cast("int"))
dw = Window.partitionBy("station_id").orderBy("date")
dd = dd.withColumn("grp", F.sum(1 - F.col("dry")).over(dw))                                      # increments at each wet day
dd = dd.withColumn("dry_run", F.sum("dry").over(Window.partitionBy("station_id", "grp").orderBy("date")))
dd.groupBy("region").agg(F.max("dry_run").alias("longest_dry_spell_days")).show()

# ------------------------------------------------------------ 5. MLlib flood early-warning (12 h horizon)
H = 12
sw_ = Window.partitionBy("station_id").orderBy("timestamp")
feat = rd
for h in (1, 3, 6, 24, 72): feat = feat.withColumn(f"rain_{h}h", F.sum("rainfall_mm").over(sw_.rowsBetween(-(h - 1), 0)))
feat = (feat.withColumn("level_d3", F.col("river_level_m") - F.lag("river_level_m", 3).over(sw_))
            .withColumn("margin", F.col("flood_stage_m") - F.col("river_level_m"))
            .withColumn("fut_max", F.max("river_level_m").over(sw_.rowsBetween(1, H)))
            .withColumn("label", ((F.col("fut_max") > F.col("flood_stage_m")) & (F.col("river_level_m") <= F.col("flood_stage_m"))).cast("double"))
            .withColumn("hour", F.hour("timestamp")).dropna(subset=["level_d3", "fut_max"]))
cols = ["rain_1h", "rain_3h", "rain_6h", "rain_24h", "rain_72h", "soil_moisture_pct", "river_level_m", "level_d3", "margin", "temp_c", "humidity_pct", "elevation_m", "slope_deg", "hour"]
data = VectorAssembler(inputCols=cols, outputCol="features", handleInvalid="skip").transform(feat).select("timestamp", "label", "features")
train, test = data.filter("timestamp < '2025-07-01'"), data.filter("timestamp >= '2025-07-01'")        # chronological split
ratio = train.filter("label=0").count() / max(train.filter("label=1").count(), 1)
train = train.withColumn("w", F.when(F.col("label") == 1, F.lit(ratio)).otherwise(F.lit(1.0)))        # class-imbalance weights
for name, est in {"RandomForest": RandomForestClassifier(numTrees=100, maxDepth=10, weightCol="w", seed=1),
                  "GBT": GBTClassifier(maxIter=60, maxDepth=5, weightCol="w", seed=1)}.items():
    m = est.fit(train); p = m.transform(test)
    pr = BinaryClassificationEvaluator(metricName="areaUnderPR").evaluate(p); roc = BinaryClassificationEvaluator(metricName="areaUnderROC").evaluate(p)
    print(f"{name}: ROC-AUC={roc:.3f} PR-AUC={pr:.3f}")
    if name == "RandomForest": print(sorted(zip(cols, m.featureImportances.toArray()), key=lambda x: -x[1])[:8])

# ------------------------------------------------------------ 6. Structured Streaming: Kafka -> windowed alerts
# Topic 'river_readings' receives JSON: {"station_id","timestamp","rainfall_mm","river_level_m","flood_stage_m"}
def start_stream(bootstrap="localhost:9092"):
    schema = StructType([StructField("station_id", StringType()), StructField("timestamp", TimestampType()), StructField("rainfall_mm", DoubleType()),
                         StructField("river_level_m", DoubleType()), StructField("flood_stage_m", DoubleType())])
    s = (spark.readStream.format("kafka").option("kafka.bootstrap.servers", bootstrap).option("subscribe", "river_readings").load()
         .select(F.from_json(F.col("value").cast("string"), schema).alias("j")).select("j.*").withWatermark("timestamp", "30 minutes"))
    agg = (s.groupBy(F.window("timestamp", "3 hours", "1 hour"), "station_id")
             .agg(F.sum("rainfall_mm").alias("rain_3h"), F.max("river_level_m").alias("level_max"),
                  (F.max("river_level_m") - F.min("river_level_m")).alias("rise"), F.max("flood_stage_m").alias("stage")))
    alerts = (agg.withColumn("alert", F.when(F.col("level_max") >= F.col("stage"), "FLOOD")
                                      .when((F.col("rain_3h") >= 25) & (F.col("rise") >= 0.25), "WARNING")
                                      .when(F.col("rain_3h") >= 25, "WATCH")).filter("alert IS NOT NULL"))
    return (alerts.writeStream.outputMode("update").format("console").option("truncate", False)
            .option("checkpointLocation", "/tmp/chk_alerts").start())       # production sink: Kafka topic 'alerts' / MongoDB / SMS gateway
# start_stream().awaitTermination()    # needs a running Kafka broker, see README
spark.stop()
