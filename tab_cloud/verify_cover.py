import json, glob, os, struct
D = "/root/autodl-tmp/models/qwen3-vl-30b-awq"
for fp in sorted(glob.glob(D + "/model-*.safetensors")):
    sz = os.path.getsize(fp)
    with open(fp, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    need = 8 + n
    for k, v in hdr.items():
        if k == "__metadata__":
            continue
        end = v.get("data_offsets", [0, 0])[1]
        if end > need:
            need = 8 + n + end
    status = "OK" if need <= sz else f"TRUNCATED (need {need}, have {sz}, missing {need-sz})"
    print(os.path.basename(fp), f"{sz/1e9:.3f}GB", status)
