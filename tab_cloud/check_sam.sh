#!/bin/bash
echo "=== 已装分割相关包 ==="
/root/autodl-tmp/tabenv/bin/pip list 2>/dev/null | grep -iE 'sam2|segment-anything|sam3' || echo "(无 sam2 包)"
echo "=== transformers 里的 Sam2/Sam3 类 ==="
/root/autodl-tmp/tabenv/bin/python - <<'PY'
import transformers
names = [n for n in dir(transformers) if 'Sam2' in n or 'Sam3' in n]
print('version:', transformers.__version__)
print('classes:', names)
PY
