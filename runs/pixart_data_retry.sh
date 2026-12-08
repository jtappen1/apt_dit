#!/bin/bash
# Resumable teacher-data generation; each attempt skips finished shards.
source scripts/env.sh
for split in train eval; do
  n=10000; [ "$split" = eval ] && n=5000
  for attempt in 1 2 3 4; do
    .venv/bin/python -m apt_dit.pixart_data --split $split --n $n && break
    echo "[$split] attempt $attempt failed; retrying"
  done
done
