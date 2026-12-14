// NoSQL (MongoDB) document model for serving layer - latest state + alerts per station
db.station_state.createIndex({ station_id: 1 }, { unique: true });
db.station_state.createIndex({ loc: "2dsphere" });                         // geospatial queries ("stations within 20 km")
db.alerts.createIndex({ station_id: 1, issued_at: -1 });
db.alerts.createIndex({ issued_at: 1 }, { expireAfterSeconds: 60 * 60 * 24 * 90 });   // TTL: keep 90 days
db.station_state.insertOne({ station_id: "ST020", region: "Wetlands", loc: { type: "Point", coordinates: [32.18, 1.95] },
  latest: { ts: ISODate("2025-10-17T14:00:00Z"), rain_1h: 41.2, river_level_m: 3.9, soil_pct: 49.8 }, flood_stage_m: 3.3, risk_12h: 0.81 });
db.alerts.insertOne({ station_id: "ST020", level: "WARNING", issued_at: ISODate("2025-10-17T14:05:00Z"), prob: 0.81, channels: ["sms", "dashboard"] });
