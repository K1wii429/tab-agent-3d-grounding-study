import json, glob
for f in glob.glob("/root/autodl-tmp/mask_cache/*.json"):
    d = json.load(open(f))
    print(f.split("/")[-1], "keys:", len(d), "true:", sum(1 for v in d.values() if v))
