#!/bin/bash
for TAG in vlplus a3b; do
  F=/root/autodl-tmp/results_$TAG/results.jsonl
  [ -f "$F" ] || continue
  echo "=== $TAG ==="
  cat "$F"
done
