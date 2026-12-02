# -*- coding: utf-8 -*-
"""只取数：不重跑任何查询，把诊断产物打包下载后关机。

用法（凭证走环境变量）：
    python fetch_diag_only.py
"""
import os
import sys
import time

sys.path.insert(0, r"D:\tab_cloud")
from gate_driver import conn, run, log  # noqa: E402

H = os.environ.get('TAB_SSH_HOST', '')
P = int(os.environ.get('TAB_SSH_PORT', '22'))
U = os.environ.get('TAB_SSH_USER', 'root')
W = os.environ.get('TAB_SSH_PASSWORD', '')
LOCAL = r"D:\tab_cloud\diag_results"

PACK = r'''
set -u
D=/root/diag
mkdir -p $D
echo "--- 进程 ---"
ps -eo args | grep -c '[r]un_benchmark\.py'
echo "--- 结果计数 ---"
ls /root/autodl-tmp/diag_out/res_q*.json 2>/dev/null | wc -l
wc -l < $D/candidates.jsonl 2>/dev/null || echo 0
echo "--- 打包（含未完成部分）---"
cd /root && tar czf $D/diag_fetch.tgz \
  autodl-tmp/diag_out diag/candidates.jsonl diag/diag.log diag/summary.md \
  --exclude='*.pth' --exclude='*.ply' --exclude='*.png' --exclude='*.jpg' 2>/dev/null
ls -lh $D/diag_fetch.tgz $D/diag_results.tgz 2>/dev/null
echo PACK_OK
'''


def main():
    log("连接中 ...")
    c = conn(H, P, U, W)
    code, out, err = run(c, PACK, timeout=300)
    print(out.strip() or err.strip()[-800:])

    os.makedirs(LOCAL, exist_ok=True)
    sftp = c.open_sftp()
    got = []
    for name in ("diag_fetch.tgz", "diag_results.tgz", "summary.md", "candidates.jsonl", "diag.log"):
        remote = f"/root/diag/{name}"
        local = os.path.join(LOCAL, name)
        try:
            sftp.get(remote, local)
            got.append((name, os.path.getsize(local)))
            log(f"  ✅ {name} ({os.path.getsize(local)} B)")
        except Exception as e:
            log(f"  ⚠️ {name} 取不到: {e}")
    sftp.close()

    if not got:
        log("❌ 什么都没取到")
        c.close()
        return 1

    # 本地解压供分析
    import subprocess
    for name, _ in got:
        if name.endswith('.tgz'):
            subprocess.run(['tar', '-xzf', os.path.join(LOCAL, name), '-C',
                            os.path.join(LOCAL, 'extracted_' + name.replace('.tgz', ''))],
                           capture_output=True)

    log("关机 ...")
    try:
        run(c, 'sync; nohup sh -c "sleep 3; shutdown -h now" >/dev/null 2>&1 & echo OK', timeout=30)
    except Exception:
        pass
    c.close()

    for _ in range(30):
        time.sleep(10)
        try:
            conn(H, P, U, W, timeout=8).close()
        except Exception:
            log("✅ 实例已关机")
            break
    return 0


if __name__ == '__main__':
    sys.exit(main())
