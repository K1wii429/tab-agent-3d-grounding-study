"""从论文官方结果文件重建 250 条评测标注（scanrefer_val_250_refined.json）

来源：TAB-Agent 仓库 results/scanref_results.json（250 条，含 gt_bbox），
字段与之前跑的 anno_ab2.json 一致：scene_id / object_id / object_name / description。
object_name 用 query 里的名词粗略推断（仅用于日志打印，不参与评分）。
"""
import json
import re

SRC = r"C:\Users\K1wii\Work\TAB-Agent\results\scanref_results.json"
DST = r"D:\tab_cloud\anno_250.json"
DST_REF = r"D:\tab_cloud\anno_250_with_gt.json"

NOUNS = ["towel", "chair", "table", "door", "sofa", "bed", "cabinet", "shelf", "desk",
         "lamp", "picture", "window", "monitor", "trash", "box", "bag", "pillow", "blanket",
         "tv", "television", "keyboard", "mouse", "cup", "bottle", "laptop", "printer",
         "remote", "fan", "sink", "toilet", "shower", "bathtub", "mirror", "rug", "curtain",
         "stool", "bench", "drawer", "dresser", "nightstand", "counter", "fridge", "oven",
         "microwave", "plant", "clock", "speaker", "phone", "book", "clothes", "towel rack"]


def guess_name(q: str) -> str:
    ql = q.lower()
    for n in NOUNS:
        if n in ql:
            return n
    m = re.search(r"\b(?:a|an|the)\s+([a-z]+)\b", ql)
    return m.group(1) if m else "object"


src = json.load(open(SRC, encoding="utf-8"))
anno, outro = [], []
for x in src:
    name = guess_name(x["query"])
    anno.append({
        "scene_id": x["scene_id"],
        "object_id": str(x["object_id"]),
        "object_name": name,
        "description": x["query"].strip(),
    })
    outro.append({
        "idx": len(anno) - 1,
        "scene_id": x["scene_id"],
        "object_id": str(x["object_id"]),
        "object_name": name,
        "description": x["query"].strip(),
        "gt_bbox": x["gt_bbox"],
        "type": x.get("type"),
        "paper_iou": x.get("iou"),
    })

json.dump(anno, open(DST, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
json.dump(outro, open(DST_REF, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

scenes = sorted({a["scene_id"] for a in anno})
open(r"D:\tab_cloud\scenes_250.txt", "w", encoding="utf-8").write("\n".join(scenes) + "\n")

print(f"标注 {len(anno)} 条 -> {DST}")
print(f"含 gt 版本 -> {DST_REF}")
print(f"唯一场景 {len(scenes)} 个 -> D:\\tab_cloud\\scenes_250.txt")
print("前 3 条：")
for a in anno[:3]:
    print("  ", a["scene_id"], a["object_id"], a["object_name"], "|", a["description"][:60])
print("论文平均 IoU:", round(sum(x["iou"] for x in src) / len(src), 4))
