"""
SSH/SFTP 自动化助手（AutoDL 云端评测用）
用法:
  python ssh_run.py check                              # 预检 GPU、磁盘、数据盘与核心文件
  python ssh_run.py run  "远程命令" [超时秒数]          # 执行并等待（可超时）
  python ssh_run.py kick "远程命令"                     # nohup 后台启动，立即返回
  python ssh_run.py log  /path/log.file [tail行数]      # 看远端日志尾部
  python ssh_run.py put  本地路径 远端路径               # 上传文件或递归上传目录
  python ssh_run.py get  远端文件 本地路径               # 下载远端文件到本地
"""
import sys
import os
import time
import socket
import paramiko

HOST = os.environ.get("TAB_SSH_HOST", "")
PORT = int(os.environ.get("TAB_SSH_PORT", "22"))
USER = os.environ.get("TAB_SSH_USER", "root")
PASSWORD = os.environ.get("TAB_SSH_PASSWORD", "")


def resolve_host(host: str) -> str:
    """Resolve hostname to IPv4 address when possible to avoid Windows IPv6 stall."""
    try:
        return socket.getaddrinfo(host, None, socket.AF_INET)[0][4][0]
    except OSError:
        return host


def client():
    if not HOST:
        raise RuntimeError("TAB_SSH_HOST 未设置")
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(resolve_host(HOST), port=PORT, username=USER, password=PASSWORD,
              timeout=30, banner_timeout=30, auth_timeout=30,
              look_for_keys=False, allow_agent=False)
    return c


def run(cmd, timeout=600):
    c = client()
    try:
        stdin, stdout, stderr = c.exec_command(cmd, timeout=timeout)
        out = stdout.read().decode("utf-8", "replace")
        err = stderr.read().decode("utf-8", "replace")
        code = stdout.channel.recv_exit_status()
        if out.strip():
            print(out.rstrip())
        if err.strip():
            print("[stderr]", err.rstrip())
        print(f"[exit {code}]")
        return code
    finally:
        c.close()


def kick(cmd):
    c = client()
    try:
        wrapped = f"nohup bash -c {shell_quote(cmd)} > /dev/null 2>&1 & echo KICKED pid=$!"
        stdin, stdout, stderr = c.exec_command(wrapped, timeout=30)
        print(stdout.read().decode().strip())
    finally:
        c.close()


def shell_quote(s):
    return "'" + s.replace("'", "'\\''") + "'"


def log(path, tail=40):
    run(f"tail -n {tail} {shell_quote(path)} 2>/dev/null || echo '(log 不存在)'", timeout=60)


def put(local_dir, remote_dir):
    if not os.path.exists(local_dir):
        raise FileNotFoundError(local_dir)
    c = client()
    try:
        sftp = c.open_sftp()

        def mkdirs(rpath):
            parts = rpath.strip("/").split("/")
            cur = ""
            for p in parts:
                cur += "/" + p
                try:
                    sftp.stat(cur)
                except IOError:
                    sftp.mkdir(cur)

        if os.path.isfile(local_dir):
            base = os.path.basename(local_dir)
            last = remote_dir.rstrip("/").split("/")[-1]
            # 末段带扩展名 -> 当作完整目标路径；否则当作目录
            if "." in last:
                rp = remote_dir.rstrip("/")
                mkdirs(os.path.dirname(rp) or "/")
            else:
                mkdirs(remote_dir)
                rp = f"{remote_dir.rstrip('/')}/{base}"
            sftp.put(local_dir, rp)
            print(f"[put] 1 个文件 -> {rp}")
            return
        n = 0
        for root, dirs, files in os.walk(local_dir):
            dirs[:] = [d for d in dirs if d != "__pycache__"]
            rel = os.path.relpath(root, local_dir).replace("\\", "/")
            rdir = remote_dir if rel == "." else f"{remote_dir}/{rel}"
            mkdirs(rdir)
            for fn in files:
                lp = os.path.join(root, fn)
                rp = f"{rdir}/{fn}"
                sftp.put(lp, rp)
                n += 1
        print(f"[put] {n} 个文件 -> {remote_dir}")
    finally:
        c.close()


def get(remote_path, local_path):
    """Download a remote file via SFTP to a local file or directory."""
    if os.path.isdir(local_path) or local_path.endswith(("/", "\\")):
        dst = os.path.join(local_path, os.path.basename(remote_path.rstrip("/")))
    else:
        dst = local_path
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    c = client()
    try:
        sftp = c.open_sftp()
        sftp.get(remote_path, dst)
        size = os.path.getsize(dst)
        print(f"[get] {remote_path} -> {dst} ({size} bytes)")
    finally:
        c.close()


def check():
    """Run AutoDL pre-flight checks for GPU, disk, data paths, and scene counts."""
    cmd = (
        "nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader; "
        "df -h /root/autodl-tmp; "
        "ls -ld /root/autodl-tmp/tabenv/bin/python /root/autodl-tmp/models/sam3 "
        "/root/anno_250_with_gt.json /root/relay_key; "
        "echo scannet-frames=$(find /root/autodl-tmp/scannet-frames -mindepth 1 -maxdepth 1 -type d | wc -l); "
        "echo scannet-dataset=$(find /root/autodl-tmp/scannet-dataset -mindepth 1 -maxdepth 1 -type d | wc -l)"
    )
    return run(cmd, timeout=60)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    mode = sys.argv[1]
    if mode == "run":
        sys.exit(run(sys.argv[2], timeout=int(sys.argv[3]) if len(sys.argv) > 3 else 600))
    elif mode == "kick":
        kick(sys.argv[2])
    elif mode == "log":
        log(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 40)
    elif mode == "put":
        put(sys.argv[2], sys.argv[3])
    elif mode == "get":
        get(sys.argv[2], sys.argv[3])
    elif mode == "check":
        sys.exit(check())
    else:
        print(__doc__)
