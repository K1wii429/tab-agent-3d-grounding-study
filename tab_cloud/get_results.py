"""从云实例下载评测结果（SFTP）"""
import os
import sys
import paramiko

HOST = os.environ.get("TAB_SSH_HOST", "connect.cqa1.seetacloud.com")
PORT = int(os.environ.get("TAB_SSH_PORT", "26398"))
USER = os.environ.get("TAB_SSH_USER", "root")
PASSWORD = os.environ.get("TAB_SSH_PASSWORD", "IHSaLxvrgfMc")

LOCAL = r"D:\tab_cloud\results_api"
REMOTE = "/root/autodl-tmp"

# (远端路径, 本地相对路径)
FILES = [
    ("results_api/results.jsonl", "results.jsonl"),
    ("results_api/res_q000.json", "res_q000.json"),
    ("results_api/res_q001.json", "res_q001.json"),
    ("results_api/eval_stdout.log", "eval_stdout.log"),
    ("results_api/guard.log", "guard.log"),
    ("results/usage.jsonl", "usage.jsonl"),
    ("eval_workspace_api/q000/chat_history.json", "q000_chat_history.json"),
    ("eval_workspace_api/q001/chat_history.json", "q001_chat_history.json"),
    ("eval_workspace_api/q000/final_images.json", "q000_final_images.json"),
    ("eval_workspace_api/q001/final_images.json", "q001_final_images.json"),
    ("eval_workspace_api/q000/image_files.json", "q000_image_files.json"),
    ("eval_workspace_api/q001/image_files.json", "q001_image_files.json"),
    ("eval_workspace_api/q000/vlm_ranked_image_files.json", "q000_vlm_ranked.json"),
    ("eval_workspace_api/q001/vlm_ranked_image_files.json", "q001_vlm_ranked.json"),
]

c = paramiko.SSHClient()
c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
c.connect(HOST, port=PORT, username=USER, password=PASSWORD, timeout=30,
          banner_timeout=30, auth_timeout=30, look_for_keys=False, allow_agent=False)
sftp = c.open_sftp()
os.makedirs(LOCAL, exist_ok=True)
ok = 0
for remote, local_name in FILES:
    rp = f"{REMOTE}/{remote}"
    lp = os.path.join(LOCAL, local_name)
    try:
        sz = sftp.stat(rp).st_size
        sftp.get(rp, lp)
        print(f"[get] {remote} -> {local_name} ({sz} B)")
        ok += 1
    except IOError as e:
        print(f"[skip] {remote}: {e}")
print(f"[done] {ok}/{len(FILES)} files -> {LOCAL}")
sftp.close()
c.close()
