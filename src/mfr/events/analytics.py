"""Near-real-time queries over the event table."""

CONVERSION = """
SELECT arm, countIf(type = 'view') AS views, countIf(type = 'click') AS clicks, countIf(type = 'purchase') AS purchases,
       round(clicks / views, 5) AS click_rate, round(purchases / clicks, 5) AS buy_rate
FROM events FINAL GROUP BY arm ORDER BY arm
"""

COVERAGE = """
SELECT arm, uniqExact(item) AS items_shown, round(items_shown / {n_items:UInt32}, 5) AS coverage
FROM events FINAL WHERE type = 'view' GROUP BY arm ORDER BY arm
"""

# Conversion per customer (the unit that was randomised), with a normal interval for the difference
EXPERIMENT = """
WITH per AS (SELECT arm, customer, max(type = 'purchase') AS bought FROM events FINAL GROUP BY arm, customer),
     s AS (SELECT arm, count() AS n, avg(bought) AS p, p * (1 - p) / n AS v FROM per GROUP BY arm)
SELECT t.n AS n_treatment, c.n AS n_control, t.p AS treatment, c.p AS control, t.p - c.p AS diff,
       diff - 1.96 * sqrt(t.v + c.v) AS lo, diff + 1.96 * sqrt(t.v + c.v) AS hi
FROM s AS t, s AS c WHERE t.arm = 'treatment' AND c.arm = 'control'
"""

FRESHNESS = """
SELECT quantiles(0.5, 0.95)(dateDiff('millisecond', ts, ingested)) FROM events WHERE type = 'view'
"""

QUERIES = {"conversion": CONVERSION, "coverage": COVERAGE, "experiment": EXPERIMENT, "freshness": FRESHNESS}
