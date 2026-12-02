#!/bin/bash
# 清掉之前误建的目录，恢复正确的 anno 文件
rm -rf /root/anno_250.json
rm -rf '/root/autodl-tmp/tab_cloud/data/scanref/scanrefer_val_250_refined.json'
mkdir -p /root/autodl-tmp/tab_cloud/data/scanref
ls -la /root/autodl-tmp/tab_cloud/data/scanref/
ls -la /root/autodl-tmp/tab_cloud/download_scenes_bulk.py
