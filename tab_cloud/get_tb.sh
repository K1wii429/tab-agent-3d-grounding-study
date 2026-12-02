#!/bin/bash
L=$(ls -t /root/autodl-tmp/results/eval_*.log | head -1)
grep -B2 -A14 "Traceback" "$L" | head -34
