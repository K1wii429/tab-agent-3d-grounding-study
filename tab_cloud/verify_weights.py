import json, glob, os, struct
D = "/root/autodl-tmp/models/qwen3-vl-30b-awq"
total_bytes = 0
total_tensors = 0
ok = True
for fp in sorted(glob.glob(D + "/model-*.safetensors")):
    sz = os.path.getsize(fp)
    total_bytes += sz
    with open(fp, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        if n <= 0 or n > 5e8:
            print(os.path.basename(fp), "BAD HEADER", n)
            ok = False
            continue
        hdr = json.loads(f.read(n))
        tensors = [k for k in hdr if k != "__metadata__"]
        total_tensors += len(tensors)
        print(os.path.basename(fp), f"{sz/1e9:.2f}GB", f"{len(tensors)} tensors, hdr OK")
cfg = json.load(open(D + "/config.json"))
qc = cfg.get("quantization_config", {})
idx = json.load(open(D + "/model.safetensors.index.json"))
expected_shards = set(idx["weight_map"].values())
actual_shards = {os.path.basename(p) for p in glob.glob(D + "/model-*.safetensors")}
print("arch:", cfg.get("architectures"))
print("quant:", qc.get("quant_method"), qc.get("bits"), "| group:", qc.get("group_size"))
print(f"total {total_bytes/1e9:.2f}GB, {total_tensors} tensors")
print("index expects:", sorted(expected_shards))
print("actual      :", sorted(actual_shards))
assert expected_shards == actual_shards, "shard 集合与 index 不符！"
assert total_bytes > 13e9, "权重总量异常"
print("WEIGHTS_VERIFIED")
