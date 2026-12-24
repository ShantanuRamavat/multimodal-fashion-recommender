#!/usr/bin/env bash
# Build features in a Spark container. Usage: scripts/run_spark.sh 727 720 713
set -euo pipefail
cd "$(dirname "$0")/.."
HOST_DIR="$(pwd -W 2>/dev/null || pwd)"
MSYS_NO_PATHCONV=1 docker run --rm --user root --cpus "${SPARK_CPUS:-10}" -v "$HOST_DIR:/work" apache/spark:3.5.3-python3 \
  /opt/spark/bin/spark-submit --master "local[${SPARK_CPUS:-10}]" --driver-memory 4g \
  --conf spark.sql.shuffle.partitions=32 --conf spark.ui.enabled=false --conf spark.sql.adaptive.enabled=true \
  --conf spark.log.level=WARN \
  /work/spark/build_features.py --data /work/data --asof "$@"
