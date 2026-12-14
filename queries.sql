-- queries.sql : shared by analytics.py (SQLite) and spark_analytics.py (Spark SQL)
-- Views: rd    = cleaned hourly readings joined with stations (station_id, region, ts, date, month, rainfall_mm, temp_c,
--                humidity_pct, soil_moisture_pct, river_level_m, flood_stage_m)
--        daily = station_id, region, date, rain_mm (daily totals)

-- Q_monthly_rain_region : monthly rainfall (mean per station) by region
SELECT month, region, ROUND(SUM(rainfall_mm) / COUNT(DISTINCT station_id), 1) AS rain_mm_per_station
FROM rd GROUP BY month, region ORDER BY month, region;

-- Q_heavy_rain_filter : filtering - extreme hourly rainfall (>= 40 mm/h)
SELECT station_id, region, ts, rainfall_mm, river_level_m FROM rd
WHERE rainfall_mm >= 40 ORDER BY rainfall_mm DESC LIMIT 10;

-- Q_station_river : group + aggregate - river behaviour per station
SELECT station_id, region, ROUND(MAX(river_level_m), 2) AS max_level_m, ROUND(AVG(river_level_m), 2) AS avg_level_m,
       SUM(CASE WHEN river_level_m > flood_stage_m THEN 1 ELSE 0 END) AS hours_above_flood_stage
FROM rd GROUP BY station_id, region ORDER BY hours_above_flood_stage DESC LIMIT 10;

-- Q_region_flood_hours : flood-stage exceedance by region
SELECT region, COUNT(*) AS readings, SUM(CASE WHEN river_level_m > flood_stage_m THEN 1 ELSE 0 END) AS flood_hours,
       ROUND(100.0 * SUM(CASE WHEN river_level_m > flood_stage_m THEN 1 ELSE 0 END) / COUNT(*), 2) AS pct_time_above_stage
FROM rd GROUP BY region ORDER BY pct_time_above_stage DESC;

-- Q_unusual_daily_rain : unusual observations - daily totals more than 3 standard deviations above the station mean
WITH s AS (SELECT station_id, AVG(rain_mm) AS m, AVG(rain_mm * rain_mm) - AVG(rain_mm) * AVG(rain_mm) AS v FROM daily GROUP BY station_id)
SELECT d.station_id, d.region, d.date, ROUND(d.rain_mm, 1) AS rain_mm, ROUND(s.m, 1) AS station_mean
FROM daily d JOIN s ON d.station_id = s.station_id
WHERE d.rain_mm > s.m AND (d.rain_mm - s.m) * (d.rain_mm - s.m) > 9 * s.v ORDER BY d.rain_mm DESC LIMIT 10;
