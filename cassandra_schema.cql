-- Wide-column model for high-rate time-series (write-optimised, partitioned by station and day)
CREATE KEYSPACE env WITH replication = {'class': 'NetworkTopologyStrategy', 'dc1': 3};
CREATE TABLE env.readings_by_station_day (
  station_id text, day date, ts timestamp, rainfall_mm double, river_level_m double, soil_moisture_pct double, temp_c double,
  PRIMARY KEY ((station_id, day), ts)) WITH CLUSTERING ORDER BY (ts DESC);
