#!/bin/bash
F=$(ls /root/autodl-tmp/mask_cache/mask_filter_white*t0.5.json | head -1)
A=$(wc -l < "$F")
sleep 120
B=$(wc -l < "$F")
echo "RATE=$(( (B-A)/2 )) frames_per_min  total=$B/300"
