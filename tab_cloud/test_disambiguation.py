# -*- coding: utf-8 -*-
"""disambiguation.py 的离线单测（纯函数，不需要 torch/SAM3）。"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, r"C:\Users\K1wii\Work\TAB-Agent")
from agent.tools.disambiguation import (
    detect_ordinal, candidate_stats, rank_ids, pick_ordinal,
    build_checklist, extract_json, score_verdicts,
)

# 单测不受外部实验环境影响：显式固定为 both（默认融合模式）
os.environ['TAB_DISAMBIG_MODE'] = 'both'
os.environ.pop('TAB_DISAMBIG', None)

fails = []


def ck(name, cond, extra=""):
    print(("  [OK]   " if cond else "  [FAIL] ") + name + ("" if cond else f"  -> {extra}"))
    if not cond:
        fails.append(name)


# ---------------------------------------------------------------- 1. 序数解析
print("1) detect_ordinal（真实描述）")
cases = [
    ("the office chair is black and is pushed out from the desk. the chair is the second from the right.",
     dict(k=2, direction="right", from_end=False)),
    ("it's the third chair from the left.", dict(k=3, direction="left", from_end=False)),
    ("a chair sits near a long wooden table. it is the second chair from the right.",
     dict(k=2, direction="right", from_end=False)),
    ("it is the chair that is second to last on the right side of the table.",
     dict(k=2, direction="right", from_end=True)),
    ("The one in the middle of the three chairs. it is facing right.",
     dict(k="middle", direction="middle")),
    ("this is a rectangular flat panel monitor. it is the last monitor on the right in the front row of monitors.",
     dict(k="last", direction="right")),
    ("this is a chair. it sets between 2 tables.", None),
    ("the trash can is the second closest to the door out of the group of cans.", None),  # 复杂情况允许判不出
]
for q, want in cases:
    got = detect_ordinal(q)
    if want is None:
        ck(f"不出错/可判 None: {q[:45]}", got is None or isinstance(got, dict), got)
        continue
    ok = got is not None and all(got.get(k) == v for k, v in want.items())
    ck(f"{q[:45]} -> {want}", ok, got)

# ---------------------------------------------------------------- 1b. 回归：两类误判必须被否决
print("\n1b) 回归测试：序数/中间词误判（带 target_class）")
regress = [
    ("this is a table. this table is front of the book shelves,the book shelves it is in front of are the second and the third from the left.",
     "table", None, "idx70 序数修饰参照物"),
    ("this is a brown leather chair located under the first dark brown table immediately inside the door. it is on the middle side of the room.",
     "chair", None, "idx130 middle=房间位置"),
    ("this table is in the middle. it is square.", "table", None, "idx224 middle=房间位置"),
    ("the brown wooden chair. the chair is in the back in the middle.", "chair", None, "idx93 middle=房间位置"),
    ("there are white washing machines. they are an island in the middle of the room.", "island", None, "idx242 middle=房间位置"),
    ("The one in the middle of the three chairs. it is facing right.", "chair",
     dict(k="middle", direction="middle"), "组内中间保留"),
    ("the office chair is black and is pushed out from the desk. the chair is the second from the right.", "chair",
     dict(k=2, direction="right"), "目标序数保留"),
    ("a chair sits near a long wooden table. it is the second chair from the right.", "chair",
     dict(k=2, direction="right"), "目标序数保留2"),
    ("this is a rectangular flat panel monitor. it is the last monitor on the right in the front row of monitors.",
     "monitor", dict(k="last", direction="right"), "目标 last 保留"),
]
for q, tc, want, name in regress:
    got = detect_ordinal(q, tc)
    if want is None:
        ck(f"{name} -> 应拒绝", got is None, got)
    else:
        ck(f"{name} -> {want}", got is not None and all(got.get(k) == v for k, v in want.items()), got)

# ---------------------------------------------------------------- 2. 候选几何
print("\n2) candidate_stats / rank / pick（合成掩码）")
H, W = 480, 640
results = []
# 三个候选，横向排列：id0 在左(u=100)，id1 中(u=320)，id2 右(u=540)
for cx in (100, 320, 540):
    m = np.zeros((H, W), dtype=bool)
    m[200:280, cx - 30:cx + 30] = True
    results.append({"masks": m})

stats = candidate_stats(results)
ck("三个候选都有效", sum(1 for s in stats if s["valid"]) == 3, stats)
ck("u 坐标近似正确", abs(stats[0]["u"] - 100) < 2 and abs(stats[2]["u"] - 540) < 2,
   [round(s["u"], 1) for s in stats])

# 真实 SAM3 输出是 dict: {'masks': [N,H,W], 'boxes': ...}
stats_dict = candidate_stats({"masks": np.stack([r["masks"] for r in results]),
                              "boxes": np.zeros((3, 4))})
ck("dict 结构（SAM3 原始输出）也能解析", sum(1 for s in stats_dict if s["valid"]) == 3, stats_dict)
ck("dict 结构 u 一致", abs(stats_dict[1]["u"] - 320) < 2, stats_dict[1]["u"])
ck("dict 结构下序数也能取",
   pick_ordinal(stats_dict, dict(k=1, direction="right", from_end=False)) == 2)

ck("从右数第 1 个 = id2", pick_ordinal(stats, dict(k=1, direction="right", from_end=False)) == 2)
ck("从右数第 2 个 = id1", pick_ordinal(stats, dict(k=2, direction="right", from_end=False)) == 1)
ck("从右数第 3 个 = id0", pick_ordinal(stats, dict(k=3, direction="right", from_end=False)) == 0)
ck("从左数第 1 个 = id0", pick_ordinal(stats, dict(k=1, direction="left", from_end=False)) == 0)
ck("从左数第 3 个 = id2", pick_ordinal(stats, dict(k=3, direction="left", from_end=False)) == 2)
ck("倒数第 2 个（从右）= id1", pick_ordinal(stats, dict(k=2, direction="right", from_end=True)) == 1)
ck("最后一个 = id0", pick_ordinal(stats, dict(k="last", direction="right", from_end=True)) == 0)
ck("中间那个 = id1", pick_ordinal(stats, dict(k="middle", direction="middle")) == 1)
ck("k 超范围返回 None", pick_ordinal(stats, dict(k=5, direction="right", from_end=False)) is None)
ck("无方向返回 None", pick_ordinal(stats, dict(k=2, direction=None, from_end=False)) is None)
ck("单候选返回 None", pick_ordinal([stats[0]], dict(k=1, direction="right", from_end=False)) is None)

# ---------------------------------------------------------------- 3. 清单
print("\n3) build_checklist")
pq = {
    "target_class": "chair",
    "attributes": ["black", "office"],
    "conditions": ["second from the right", "near the desk"],
}
cl = build_checklist(pq, "the second black office chair from the right near the desk")
ck("类别+属性+关系都被拆出", len(cl) >= 5, cl)
ck("包含序数约束", any("counting from" in c for c in cl), cl)
ck("空 parsed_query 也能兜底", isinstance(build_checklist({}, "a chair"), list))

# ---------------------------------------------------------------- 4. JSON 解析
print("\n4) extract_json（脏输出）")
raw_ok = '{"candidates":[{"id":0,"verdicts":["yes","no"]}],"chosen":0}'
ck("纯 JSON", extract_json(raw_ok)["chosen"] == 0)
ck("带 ```json 围栏", extract_json("```json\n" + raw_ok + "\n```")["chosen"] == 0)
ck("前后有废话", extract_json("Sure! Here it is:\n" + raw_ok + "\nHope this helps.")["chosen"] == 0)
ck("无 JSON 返回 None", extract_json("I think candidate 1 is best.") is None)

# ---------------------------------------------------------------- 5. 打分
print("\n5) score_verdicts")
data = {"candidates": [
    {"id": 0, "verdicts": ["yes", "no", "no"], "evidence": "wrong side"},
    {"id": 1, "verdicts": ["yes", "yes", "yes"], "evidence": "all match"},
    {"id": 2, "verdicts": ["no", "yes", "yes"], "evidence": "not a chair"},
], "chosen": 1}
pairs = score_verdicts(data, 3)
ck("满分候选排第一", pairs[0][1] == 1 and pairs[0][0] == 3, pairs)
ck("类别不符的排最后（直接不合格）", pairs[-1][1] == 2 and pairs[-1][0] < 0, pairs)
ck("空数据返回空", score_verdicts({}, 3) == [])

# ---------------------------------------------------------------- 6. 融合决策（mock client）
print("\n6) identify_target_id 融合逻辑（mock client）")


class MockClient:
    def __init__(self, payloads):
        self.payloads = payloads
        self.n = 0

    def response(self, messages):
        p = self.payloads[min(self.n, len(self.payloads) - 1)]
        self.n += 1
        return p if isinstance(p, str) else json.dumps(p)


from agent.tools.disambiguation import identify_target_id

os.environ['TAB_DISAMBIG_MODE'] = 'both'

# 场景 A：序数词描述，VLM 选错(0)，几何应纠正为 2（从右数第 1）
mc = MockClient([{"candidates": [{"id": 0, "verdicts": ["yes", "yes"]},
                                 {"id": 2, "verdicts": ["yes", "no"]}], "chosen": 0},
                 {"violated": False}])
got = identify_target_id(mc, "fake.png", results,
                         "the chair is the second from the right.", {"target_class": "chair"})
ck("序数场景：几何覆盖 VLM 的错误选择", got == 1, got)  # 从右数第 2 个 = id1

# 场景 B：无方向约束，走清单投票
mc2 = MockClient([{"candidates": [{"id": 0, "verdicts": ["no", "no"]},
                                  {"id": 1, "verdicts": ["yes", "yes"]}], "chosen": 1},
                  {"violated": False}])
got2 = identify_target_id(mc2, "fake.png", results, "a chair near the desk", {"target_class": "chair"})
ck("非序数场景：按清单得分选 id1", got2 == 1, got2)

# 场景 C：模型输出无法解析 -> 返回 None（调用方回退）
mc3 = MockClient(["not json at all", "still not json"])
got3 = identify_target_id(mc3, "fake.png", results, "a chair", {"target_class": "chair"})
ck("解析失败返回 None（可回退）", got3 is None, got3)

# 场景 D：自检发现违规并改选
mc4 = MockClient([{"candidates": [{"id": 1, "verdicts": ["yes", "yes"]}], "chosen": 1},
                  {"violated": True, "which": "not near the desk", "better_candidate": 2}])
got4 = identify_target_id(mc4, "fake.png", results, "a chair near the desk", {"target_class": "chair"})
ck("自检可改选到 better_candidate", got4 == 2, got4)

# 场景 E/F：三种模式的行为契约
os.environ['TAB_DISAMBIG_MODE'] = 'geo'
mc5 = MockClient(["not json"])
ck("geo 模式 + 无序号 -> 不干预(None)", identify_target_id(mc5, "f.png", results, "a chair near the desk", {"target_class": "chair"}) is None)
mc6 = MockClient(["not json"])
ck("geo 模式 + 有序数 -> 几何生效(id=1)",
   identify_target_id(mc6, "f.png", results, "the second chair from the right", {"target_class": "chair"}) == 1)

os.environ['TAB_DISAMBIG_MODE'] = 'checklist'
mc7 = MockClient([{"candidates": [{"id": 0, "verdicts": ["yes", "no"]}, {"id": 2, "verdicts": ["yes", "yes"]}], "chosen": 2},
                  {"violated": False}])
ck("checklist 模式 -> 按清单选(id=2)",
   identify_target_id(mc7, "f.png", results, "the second chair from the right", {"target_class": "chair"}) == 2)

os.environ['TAB_DISAMBIG_MODE'] = 'both'

print("\n===== 结果 =====")
print("全部通过" if not fails else f"失败 {len(fails)} 项: {fails}")
sys.exit(0 if not fails else 1)
