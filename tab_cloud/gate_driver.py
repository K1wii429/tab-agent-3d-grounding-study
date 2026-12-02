# -*- coding: utf-8 -*-
"""门禁实验全自动驱动：上传 -> 启动 -> 轮询 -> 下载 -> 通知关机 -> 校验关机。

用法（凭证通过环境变量或参数给）：
  set TAB_SSH_HOST=1.2.3.4 & set TAB_SSH_PORT=22 & set TAB_SSH_USER=root & set TAB_SSH_PASSWORD=xxx
  python gate_driver.py

设计：每轮探测都用**短连接**，网络抖动不会让整个流程挂掉。
"""
import argparse
import os
import posixpath
import sys
import time

import paramiko

LOCAL_DIR = r"D:\tab_cloud"
TAB_LOCAL = r"C:\Users\K1wii\Work\TAB-Agent"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def conn(host, port, user, pwd, timeout=30):
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(host, port=port, username=user, password=pwd, timeout=timeout,
              banner_timeout=timeout, auth_timeout=timeout,
              look_for_keys=False, allow_agent=False)
    return c


def run(c, cmd, timeout=120):
    stdin, stdout, stderr = c.exec_command(cmd, timeout=timeout)
    out = stdout.read().decode('utf-8', 'ignore')
    err = stderr.read().decode('utf-8', 'ignore')
    code = stdout.channel.recv_exit_status()
    return code, out, err


def mkdirs(sftp, path):
    parts = []
    p = path
    while p and p != '/':
        parts.append(p)
        p = posixpath.dirname(p)
    for d in reversed(parts):
        try:
            sftp.stat(d)
        except IOError:
            try:
                sftp.mkdir(d)
            except IOError:
                pass


def upload(sftp, local, remote):
    mkdirs(sftp, posixpath.dirname(remote))
    sftp.put(local, remote)
    size = sftp.stat(remote).st_size
    log(f"  上传 {os.path.basename(local):<32} -> {remote}  ({size} B)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--host', default=os.environ.get('TAB_SSH_HOST', ''))
    ap.add_argument('--port', type=int, default=int(os.environ.get('TAB_SSH_PORT', '22')))
    ap.add_argument('--user', default=os.environ.get('TAB_SSH_USER', 'root'))
    ap.add_argument('--password', default=os.environ.get('TAB_SSH_PASSWORD', ''))
    ap.add_argument('--poll', type=int, default=60)
    ap.add_argument('--max-hours', type=float, default=14.0)
    ap.add_argument('--gate-dir', default='/root/gate', help='云端产物目录')
    ap.add_argument('--script', default='/root/run_gate.sh', help='云端编排脚本')
    ap.add_argument('--local-dir', default=r'D:\tab_cloud\gate_results', help='本地落盘目录')
    ap.add_argument('--artifacts', default='',
                    help='逗号分隔的远端产物路径；留空则按 gate/gate2 约定推导')
    ap.add_argument('--no-start', action='store_true',
                    help='不重新启动云端实验，只轮询/下载（实验已在跑时用）')
    args = ap.parse_args()

    if not args.host or not args.password:
        log("缺少 host/password（用 --host/--password 或环境变量 TAB_SSH_HOST/TAB_SSH_PASSWORD）")
        return 2

    H, P, U, W = args.host, args.port, args.user, args.password
    GATE = args.gate_dir.rstrip('/')
    SCRIPT = args.script

    # ---------------------------------------------------------------- 1. 探测路径
    log("连接并探测云端目录结构 ...")
    c = conn(H, P, U, W)
    code, out, err = run(c, r'''
for d in /root/autodl-tmp/tab-agent /root/tab-agent /workspace/tab-agent; do [ -d "$d" ] && { echo "TAB=$d"; break; }; done
for d in /root/autodl-tmp/tab_cloud /root/tab_cloud; do [ -d "$d" ] && { echo "CLOUD=$d"; break; }; done
for p in /root/autodl-tmp/tabenv/bin/python /root/tabenv/bin/python; do [ -x "$p" ] && { echo "PY=$p"; break; }; done
[ -f /root/relay_key ] && echo "KEY=relay_key"
[ -d /root/autodl-tmp/scannet-frames ] && echo "FRAMES=ok"
[ -d /root/autodl-tmp/models/sam3 ] && echo "SAM=ok"
echo "GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)"
df -h /root/autodl-tmp 2>/dev/null | tail -1
''')
    print(out.strip())
    kv = dict(l.split('=', 1) for l in out.strip().splitlines() if '=' in l and not l.startswith('/dev'))
    TAB = kv.get('TAB')
    CLOUD = kv.get('CLOUD')
    if not TAB or not CLOUD:
        log("❌ 云端目录探测失败，停止。请确认这是那台跑过 TAB-Agent 的机器。")
        c.close()
        return 1
    log(f"TAB={TAB}  CLOUD={CLOUD}")

    # ---------------------------------------------------------------- 2. 上传
    log("上传文件（只上传新文件，不改动你的其他代码）...")
    sftp = c.open_sftp()
    upload(sftp, os.path.join(TAB_LOCAL, r"agent\tools\disambiguation.py"),
           f"{TAB}/agent/tools/disambiguation.py")
    upload(sftp, os.path.join(TAB_LOCAL, r"agent\tools\diag_candidates.py"),
           f"{TAB}/agent/tools/diag_candidates.py")
    for f in ("patch_disambig.py", "patch_temp.py", "test_disambiguation_cloud.py",
              "compare_gate.py", "run_gate.sh", "run_gate2.sh",
              "patch_diag.py", "summarize_diag.py", "run_diag.sh"):
        upload(sftp, os.path.join(LOCAL_DIR, f), f"/root/{f}")
    sftp.close()

    # ---------------------------------------------------------------- 3. 启动
    if args.no_start:
        log("--no-start：跳过启动，只轮询已有实验")
        c.close()
    else:
        # 防重复：先确认没有正在跑的 run_gate.sh
        code, out, err = run(c, "ps -eo args | grep -c '[r]un_gate\\.sh'")
        if out.strip().isdigit() and int(out.strip()) > 0:
            log(f"⚠️ 云端已有 {out.strip()} 个 run_gate.sh 在跑，改为只轮询（不重复启动）")
            c.close()
            return main_poll(H, P, U, W, args)
        log("启动门禁实验（nohup 后台）...")
        code, out, err = run(c, f'mkdir -p {GATE}; rm -f {GATE}/DONE {GATE}/FAILED {GATE}/SHUTDOWN_NOW; '
                           f'nohup bash {SCRIPT} > {GATE}/boot.log 2>&1 & echo STARTED')
        log(out.strip() or err.strip())
        c.close()

    return main_poll(H, P, U, W, args)


def main_poll(H, P, U, W, args):
    # ---------------------------------------------------------------- 4. 轮询
    GATE = args.gate_dir.rstrip('/')
    _prefix = 'gate2' if 'gate2' in GATE else 'gate'
    ARM_OFF = f'/root/autodl-tmp/{_prefix}_off'
    ARM_ON = f'/root/autodl-tmp/{_prefix}_on'
    t0 = time.time()
    deadline = t0 + args.max_hours * 3600
    last_line = ''
    while time.time() < deadline:
        time.sleep(args.poll)
        try:
            c = conn(H, P, U, W)
            code, out, err = run(
                c,
                f'ls {GATE}/DONE 2>/dev/null; ls {GATE}/FAILED 2>/dev/null; '
                f'tail -3 {GATE}/*.log 2>/dev/null | tr -d "\r"; '
                f'echo "---"; grep -ac "ARM .* 完成" {GATE}/*.log 2>/dev/null; '
                f'ls {ARM_OFF}/res_q*.json 2>/dev/null | wc -l; '
                f'ls {ARM_ON}/res_q*.json 2>/dev/null | wc -l')
            c.close()
            lines = out.strip().splitlines()
            done = any(l.endswith('/DONE') for l in lines)
            failed = any(l.endswith('/FAILED') for l in lines)
            tail = ' | '.join(lines[2:5]) if len(lines) > 4 else out.strip()[:200]
            counts = lines[-2:] if len(lines) >= 2 else ['?', '?']
            if tail != last_line:
                log(f"运行中 off={counts[0]} on={counts[1]}  {tail[:160]}")
                last_line = tail
            if failed:
                log("❌ 门禁实验标记为 FAILED，见日志（仍会尝试取回数据）")
                break
            if done:
                log(f"✅ 门禁实验完成（耗时 {(time.time()-t0)/3600:.2f}h）")
                break
            if 'syntax error' in out or 'command not found' in out or '补丁失败' in out:
                log("❌ 检测到脚本级错误，提前终止")
                break
        except Exception as e:
            log(f"轮询异常（自动重试）：{e}")
    else:
        log("⚠️ 超时未完成，尝试取回已有数据")

    # ---------------------------------------------------------------- 5. 下载
    log("下载结果 ...")
    os.makedirs(args.local_dir, exist_ok=True)
    got = []
    try:
        c = conn(H, P, U, W)
        sftp = c.open_sftp()
        prefix = 'gate2' if 'gate2' in GATE else 'gate'
        local_dir = args.local_dir
        if getattr(args, 'artifacts', ''):
            items = [(r.strip(), f'{local_dir}/' + r.strip().split('/')[-1])
                     for r in args.artifacts.split(',') if r.strip()]
        else:
            items = [
                (f'{GATE}/{prefix}_results.tgz', f'{local_dir}/{prefix}_results.tgz'),
                (f'{GATE}/{prefix}_reports.tgz', f'{local_dir}/{prefix}_reports.tgz'),
                (f'{GATE}/compare_result.md', f'{local_dir}/compare_result.md'),
            ]
            for _lp in (f'{GATE}/gate.log', f'{GATE}/gate2.log'):
                items.append((_lp, f'{local_dir}/' + _lp.split('/')[-1]))
        for remote, local in items:
            try:
                sftp.get(remote, local)
                got.append((local, os.path.getsize(local)))
                log(f"  ✅ {remote} -> {local} ({os.path.getsize(local)} B)")
            except Exception as e:
                log(f"  ⚠️ 取 {remote} 失败: {e}")
        # 通知可以关机
        sftp.close()
        code, out, err = run(c, f'touch {GATE}/SHUTDOWN_NOW; echo OK')
        log(f"已发送关机哨兵: {out.strip()}")
        c.close()
    except Exception as e:
        log(f"下载阶段异常: {e}")

    # ---------------------------------------------------------------- 6. 校验关机
    log("等待关机（最多 10 分钟）...")
    for _ in range(40):
        time.sleep(15)
        try:
            c = conn(H, P, U, W, timeout=10)
            c.close()
            continue
        except Exception:
            log("✅ 端口已关闭，实例已关机")
            break
    else:
        log("⚠️ 仍未关机，请手动确认")

    log("========== 驱动结束 ==========")
    if os.path.exists(os.path.join(args.local_dir, 'compare_result.md')):
        print('\n' + open(os.path.join(args.local_dir, 'compare_result.md'), encoding='utf-8').read())
    return 0


if __name__ == '__main__':
    sys.exit(main())
