#!/bin/bash
# 修复 conda 自带 libstdc++ 太旧（open3d 需要 GLIBCXX_3.4.30）
set -e
SYS=/usr/lib/x86_64-linux-gnu/libstdc++.so.6.0.30
echo "system libstdc++: $(ls -l $SYS 2>/dev/null || echo MISSING)"
if [ -f "$SYS" ]; then
  if [ -e /root/miniconda3/lib/libstdc++.so.6 ]; then
    cp -a /root/miniconda3/lib/libstdc++.so.6 /root/miniconda3/lib/libstdc++.so.6.bak || true
  fi
  cp -a "$SYS" /root/miniconda3/lib/libstdc++.so.6
  echo "base conda updated"
fi
for d in /root/autodl-tmp/vllm-env/lib; do
  if [ -e "$d/libstdc++.so.6" ]; then
    cp -a "$d/libstdc++.so.6" "$d/libstdc++.so.6.bak" || true
    cp -a "$SYS" "$d/libstdc++.so.6"
    echo "updated $d"
  else
    echo "no libstdc++ in $d"
  fi
done
/root/autodl-tmp/vllm-env/bin/python -c "import open3d; print('open3d', open3d.__version__)"
