-- Kafka -> ClickHouse. The Kafka table is a consumer; the materialized view moves rows into storage.
CREATE TABLE IF NOT EXISTS events_queue (
    event_id UInt64, ts Float64, type LowCardinality(String), customer UInt32, item UInt32, position UInt8,
    arm LowCardinality(String), source LowCardinality(String)
) ENGINE = Kafka
SETTINGS kafka_broker_list = 'kafka:9092', kafka_topic_list = 'events', kafka_group_name = 'clickhouse',
         kafka_format = 'JSONEachRow', kafka_num_consumers = 1, kafka_max_block_size = 65536,
         kafka_poll_max_batch_size = 65536, kafka_flush_interval_ms = 1000, kafka_skip_broken_messages = 100;

-- ReplacingMergeTree drops rows that Kafka delivers twice (same event_id).
CREATE TABLE IF NOT EXISTS events (
    event_id UInt64, ts DateTime64(3), type LowCardinality(String), customer UInt32, item UInt32, position UInt8,
    arm LowCardinality(String), source LowCardinality(String), ingested DateTime64(3) DEFAULT now64(3)
) ENGINE = ReplacingMergeTree
PARTITION BY toYYYYMMDD(ts) ORDER BY (type, customer, event_id);

CREATE MATERIALIZED VIEW IF NOT EXISTS events_mv TO events AS
SELECT event_id, fromUnixTimestamp64Milli(toInt64(ts * 1000)) AS ts, type, customer, item, position, arm, source
FROM events_queue;

-- Per-minute rollup for dashboards.
CREATE TABLE IF NOT EXISTS events_minute (
    minute DateTime, arm LowCardinality(String), type LowCardinality(String), n SimpleAggregateFunction(sum, UInt64),
    customers AggregateFunction(uniq, UInt32), items AggregateFunction(uniq, UInt32)
) ENGINE = AggregatingMergeTree ORDER BY (minute, arm, type);

CREATE MATERIALIZED VIEW IF NOT EXISTS events_minute_mv TO events_minute AS
SELECT toStartOfMinute(ts) AS minute, arm, type, count() AS n, uniqState(customer) AS customers, uniqState(item) AS items
FROM events GROUP BY minute, arm, type;
