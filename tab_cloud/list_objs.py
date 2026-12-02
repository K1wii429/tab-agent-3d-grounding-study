import os, glob
D = "/root/autodl-tmp/models/qwen3-vl-30b-awq"
big = []
for f in glob.glob(D + "/.git/lfs/objects/*/*/*"):
    sz = os.path.getsize(f)
    if sz > 5e8:
        big.append((sz, f))
big.sort(reverse=True)
for sz, f in big:
    print(sz, f)
print("count>500MB:", len(big), "total %.2fGB" % (sum(s for s,_ in big)/1e9))
