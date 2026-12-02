"""等待 AutoDL 数据盘拷贝完成：轮询关键目录 + 磁盘占用稳定性"""
import os
import sys
import time
import paramiko

HOST = os.environ.get("TAB_SSH_HOST", "")
PORT = int(os.environ.get("TAB_SSH_PORT", "22"))
USER = os.environ.get("TAB_SSH_USER", "root")
PASSWORD = os.environ.get("TAB_SSH_PASSWORD", "")

KEYS = [
    "/root/autodl-tmp/models/sam3/model.safetensors",
    "/root/autodl-tmp/vllm-env/bin/python",
    "/root/autodl-tmp/tab-agent/agent/loop.py",
    "/root/autodl-tmp/tab_cloud/run_benchmark.py",
    "/root/autodl-tmp/scannet-frames/scene0527_00/00000.jpg",
    "/root/autodl-tmp/scannet-dataset/scene0606_00/scene0606_00_vh_clean_2.ply",
]
CMD = "du -sm /root/autodl-tmp 2>/dev/null | cut -f1; " + \
      "; ".join([f"[ -e {k} ] && echo Y || echo N" for k in KEYS])


def check():
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    try:
        c.connect(HOST, port=PORT, username=USER, password=PASSWORD, timeout=25,
                  banner_timeout=25, auth_timeout=25, look_for_keys=False, allow_agent=False)
        _, out, _ = c.exec_command(CMD, timeout=60)
        lines = [l.strip() for l in out.read().decode().splitlines() if l.strip()]
        return lines
    finally:
        c.close()


def main():
    deadline = time.time() + 3600
    last_sizes = []
    while time.time() < deadline:
        try:
            lines = check()
            total = lines[0] if lines else "?"
            flags = lines[1:1 + len(KEYS)]
            n_ok = sum(1 for f in flags if f == "Y")
            print(f"[{time.strftime('%H:%M:%S')}] 数据盘 {total} MB | 关键项 {n_ok}/{len(KEYS)} | {''.join('1' if f=='Y' else '0' for f in flags)}", flush=True)
            last_sizes.append(total)
            if len(last_sizes) > 3:
                last_sizes.pop(0)
            if n_ok == len(KEYS) and len(last_sizes) == 3 and len(set(last_sizes)) == 1:
                print("COPY_COMPLETE", flush=True)
                return 0
        except Exception as e:
            print(f"[{time.strftime('%H:%M:%S')}] 连接异常: {type(e).__name__}", flush=True)
        time.sleep(45)
    print("TIMEOUT_WAITING_COPY", flush=True)
    return 1


if __name__ == "__main__":
    sys.exit(main())
