import subprocess, hashlib, os
D = "/root/autodl-tmp/models/qwen3-vl-30b-awq"
os.chdir(D)
out = subprocess.run(["git", "lfs", "ls-files", "-l"], capture_output=True, text=True, timeout=120).stdout
expect = {}
for line in out.strip().splitlines():
    parts = line.split()
    if len(parts) < 4:
        continue
    expect[parts[-1]] = parts[1].replace("sha256:", "")
print("indexed files:", len(expect))
ok = True
for path, oid in sorted(expect.items()):
    fp = os.path.join(D, path)
    h = hashlib.sha256()
    with open(fp, "rb") as f:
        while True:
            b = f.read(1 << 22)
            if not b:
                break
            h.update(b)
    match = h.hexdigest() == oid
    print(path, "OK" if match else "MISMATCH!!!")
    ok = ok and match
print("ALL_MATCH" if ok else "FAILED")
