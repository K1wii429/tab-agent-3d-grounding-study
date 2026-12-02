"""从实例拉取指定目录到本地"""
import os
import sys
import paramiko

HOST = os.environ.get("TAB_SSH_HOST", "")
PORT = int(os.environ.get("TAB_SSH_PORT", "22"))
USER = os.environ.get("TAB_SSH_USER", "root")
PASSWORD = os.environ.get("TAB_SSH_PASSWORD", "")

remote_dir = sys.argv[1] if len(sys.argv) > 1 else "/root/autodl-tmp/results_flash"
local_dir = sys.argv[2] if len(sys.argv) > 2 else r"D:\tab_cloud\results_flash"
pats = sys.argv[3:] or ["*"]

os.makedirs(local_dir, exist_ok=True)
c = paramiko.SSHClient()
c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
c.connect(HOST, port=PORT, username=USER, password=PASSWORD, timeout=30, banner_timeout=30)
sftp = c.open_sftp()


def walk(rdir, ldir):
    try:
        entries = sftp.listdir_attr(rdir)
    except IOError:
        return 0
    n = 0
    for e in entries:
        rpath = rdir + "/" + e.filename
        lpath = os.path.join(ldir, e.filename)
        if e.st_mode & 0o40000:  # dir
            if e.filename in (".git", "__pycache__", "images", "masks"):
                continue
            os.makedirs(lpath, exist_ok=True)
            n += walk(rpath, lpath)
        else:
            if pats != ["*"] and not any(__import__("fnmatch").fnmatch(e.filename, p) for p in pats):
                continue
            sftp.get(rpath, lpath)
            print(f"  {e.filename} {e.st_size/1024:.0f}KB")
            n += 1
    return n


total = walk(remote_dir, local_dir)
print(f"共 {total} 个文件 -> {local_dir}")
sftp.close()
c.close()
