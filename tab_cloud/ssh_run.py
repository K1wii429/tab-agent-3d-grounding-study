"""
SSH/SFTP 自动化助手（AutoDL 云端评测用）
用法:
  python ssh_run.py run  "远程命令"                     # 执行并等待（可超时）
  python ssh_run.py kick "远程命令"                     # nohup 后台启动，立即返回
  python ssh_run.py log  /path/log.file [tail行数]      # 看远端日志尾部
  python ssh_run.py put  本地目录 远端目录               # 递归上传目录
"""
import sys
import os
import time
import paramiko

HOST = os.environ.get("TAB_SSH_HOST", "")
PORT = int(os.environ.get("TAB_SSH_PORT", "22"))
USER = os.environ.get("TAB_SSH_USER", "root")
PASSWORD = os.environ.get("TAB_SSH_PASSWORD", "")


def client():
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(HOST, port=PORT, username=USER, password=PASSWORD,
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

        import os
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


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "run":
        sys.exit(run(sys.argv[2], timeout=int(sys.argv[3]) if len(sys.argv) > 3 else 600))
    elif mode == "kick":
        kick(sys.argv[2])
    elif mode == "log":
        log(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 40)
    elif mode == "put":
        put(sys.argv[2], sys.argv[3])
    else:
        print(__doc__)
