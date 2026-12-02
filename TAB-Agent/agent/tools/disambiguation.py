# -*- coding: utf-8 -*-
"""多候选消歧模块（方案 1 + 方案 2）

方案 1：序数词几何排序 —— 描述里出现 "second from the right" / "third from the left" /
        "the last one" 这类序数时，不再让 VLM 去数，而是由程序按候选的成对位置
        （掩码质心的图像坐标）做确定性排序，直接取第 k 个。

方案 2：约束清单校验 —— 把 query_parse 的结果拆成可核对的约束清单，要求 VLM 对
        **每一个**候选逐条判定是否符合，程序按满足条数排序取最优；再追问一次
        "你选的这个违反了哪条"，若有违反则退到次优候选。

设计原则：
  * 纯增量：通过环境变量 TAB_DISAMBIG=1 打开，关闭时完全走原逻辑；
  * 任何异常都返回 None，由调用方回退到原始的 vlm_identify_id，绝不让主流程崩；
  * 纯函数（排序、打分、解析）不依赖 torch / SAM3，方便离线单测。
"""
import json
import os
import random
import re

import numpy as np

# --------------------------------------------------------------------------
# 序数词与方向的词表
# --------------------------------------------------------------------------
_ORD_WORDS = {
    "first": 1, "1st": 1, "one": None,          # one 太歧义，不用
    "second": 2, "2nd": 2,
    "third": 3, "3rd": 3,
    "fourth": 4, "4th": 4,
    "fifth": 5, "5th": 5,
    "sixth": 6, "6th": 6,
}
_LAST_WORDS = ("last", "final", "furthest")

_DIR_LEFT = ("left", "leftmost")
_DIR_RIGHT = ("right", "rightmost")
_DIR_FRONT = ("front", "closest", "nearest", "toward")
_DIR_BACK = ("back", "behind", "farthest", "furthest")
_DIR_MID = ("middle", "center", "centre")

# 房间/建筑类词：出现这些说明 "middle" 指的是房间位置，不是组内顺序
_ROOM_WORDS = (
    "room", "house", "kitchen", "hallway", "hall", "office", "area", "space",
    "floor", "building", "apartment", "living", "dining", "bedroom", "bathroom",
    "side", "corner", "middle of the room",
)

# 常见物体名词：用于判断序数短语是不是在修饰“别的物体”（参照物）
_OBJECT_NOUNS = (
    "table", "desk", "chair", "sofa", "couch", "bed", "cabinet", "shelf", "bookcase",
    "door", "window", "monitor", "screen", "tv", "television", "lamp", "light",
    "picture", "painting", "mirror", "rug", "carpet", "curtain", "pillow", "blanket",
    "box", "bin", "trash", "bag", "basket", "bottle", "cup", "bowl", "plate", "book",
    "shelf", "shelves", "rack", "stand", "drawer", "dresser", "nightstand", "counter",
    "sink", "toilet", "shower", "bathtub", "fridge", "refrigerator", "oven", "stove",
    "microwave", "printer", "keyboard", "mouse", "laptop", "phone", "speaker", "clock",
    "plant", "vase", "towel", "clothes", "coat", "jacket", "shoe", "bicycle", "bike",
    "whiteboard", "board", "projector", "fan", "heater", "radiator", "stool", "bench",
)


def _class_tokens(target_class):
    """把 'black office chair' 拆成 ['black','office','chair']，并返回核心名词。"""
    if not target_class:
        return [], None
    toks = [t for t in re.split(r"[^a-z0-9]+", str(target_class).lower()) if t]
    keep = [t for t in toks if t not in ("the", "a", "an", "of", "with", "and")]
    core = keep[-1] if keep else None
    return keep, core


def _word_rx(w):
    return re.compile(r"\b" + re.escape(w) + r"(?:s|es)?\b", re.I)


def _mentions_class(sent, class_tokens, core):
    for t in class_tokens:
        if _word_rx(t).search(sent):
            return True
    if core and _word_rx(core).search(sent):
        return True
    return False


def _sentences(q):
    parts = re.split(r"(?<=[.!?;])\s+", q.strip())
    return [p for p in parts if p.strip()]


def _ordinal_bound_to_target(sent, pos, class_tokens, core):
    """序数所在的**局部短语**必须是在说目标，而不是在说参照物。

    用 match 之前的 50 个字符作为“主语窗口”：
    - 窗口里提到目标类别 -> 通过
    - 窗口里提到别的物体（如 “the book shelves … are the second from the left”）-> 否决
    - 窗口里没提任何物体 -> 通过（省略主语的续句，如 “it is the second from the right.”）
    """
    if not core:
        return True  # 没有类别信息时不否决，保持保守
    before = sent[max(0, pos - 50):pos]
    if _mentions_class(before, class_tokens, core):
        return True
    for n in _OBJECT_NOUNS:
        if n in (core, core + "s", core + "es"):
            continue
        if _word_rx(n).search(before):
            return False
    return True


def _middle_means_group(q, class_tokens, core):
    """判断 "middle" 是不是"组内中间"，而不是"房间中间"。"""
    # 1) "the middle one" / "the middle chair"
    if re.search(r"\b(the\s+)?middle\s+(one|item|\w+)", q):
        m = re.search(r"\b(the\s+)?middle\s+(\w+)", q)
        if m:
            word = m.group(2).lower()
            if word in ("one", "item"):
                return True
            if core and word.rstrip("s") == core:
                return True
            if word not in _ROOM_WORDS and word not in ("of", "side"):
                # "middle chair/table" 之类，直接是目标名词
                return True

    # 2) "in the middle of the three chairs" / "of the group" / "of them"
    m = re.search(r"\bin the middle of (?:the )?([a-z]+)", q)
    if m:
        nxt = m.group(1).lower()
        if nxt in ("room", "house", "area", "space", "floor", "hallway", "building"):
            return False
        if nxt in ("three", "four", "five", "six", "two", "several", "group", "them", "all"):
            return True
        if core and nxt.rstrip("s") == core:
            return True
        return False

    # 3) 其他 "middle"（"middle side of the room" / "in the middle"）-> 不是组内
    return False



def detect_ordinal(query: str, target_class: str = None):
    """从描述里解析序数需求。

    返回 None 或 dict:
        {"k": 2, "from_end": False, "direction": "right"}
        k 可以是整数，或字符串 "last"/"middle"
        direction ∈ {"left","right","front","back","middle"} 或 None

    target_class 给定时会做两项校验（否则容易被参照物/房间方位带偏）：
      1) 序数必须在“说目标”的句子里（排除 "the book shelves ... second from the left"）
      2) "middle" 必须是“组内中间”（排除 "in the middle of the room"）
    """
    if not query:
        return None
    q = query.lower()
    class_tokens, core = _class_tokens(target_class)

    def _ok(sent, pos):
        return _ordinal_bound_to_target(sent, pos, class_tokens, core)

    # 方向
    direction = None
    if any(w in q for w in _DIR_MID):
        direction = "middle"
    elif re.search(r"\b(second|third|fourth|fifth|last|first)\b[^.]{0,30}\b(left|leftmost)\b", q) or \
            re.search(r"\b(left|leftmost)\b", q):
        direction = "left"
    if direction is None:
        if re.search(r"\b(second|third|fourth|fifth|last|first)\b[^.]{0,30}\b(right|rightmost)\b", q) or \
                re.search(r"\b(right|rightmost)\b", q):
            direction = "right"
    if direction is None:
        if any(w in q for w in _DIR_FRONT):
            direction = "front"
        elif any(w in q for w in _DIR_BACK):
            direction = "back"

    # 序数
    k = None
    from_end = False

    # "second to last" / "second from the end"
    m = re.search(r"\b(second|third|fourth|fifth)\s+(to|from)\s+(the\s+)?(last|end|back)\b", q)
    if m:
        sent, off = _sent_of2(q, m.start(), m.end())
        if _ok(sent, off):
            return {"k": _ORD_WORDS.get(m.group(1), None), "from_end": True,
                    "direction": direction, "raw": m.group(0)}
        print(f"[ordinal] 忽略：序数修饰的不是目标（{m.group(0)!r}）")
        return None

    # "second from the right" / "third from the left"
    m = re.search(r"\b(second|third|fourth|fifth)\b(?:\s+\w+){0,3}\s+from\s+the\s+(left|right|front|back)\b", q)
    if m:
        sent, off = _sent_of2(q, m.start(), m.end())
        if _ok(sent, off):
            kk = _ORD_WORDS.get(m.group(1))
            dd = {"left": "left", "right": "right", "front": "front", "back": "back"}.get(m.group(2))
            return {"k": kk, "from_end": False, "direction": dd, "raw": m.group(0)}
        print(f"[ordinal] 忽略：序数修饰的不是目标（{m.group(0)!r}）")
        return None

    # "the second chair" / "the third one"
    m = re.search(r"\b(second|third|fourth|fifth)\b", q)
    if m:
        k = _ORD_WORDS.get(m.group(1))
        sent, off = _sent_of2(q, m.start(), m.end())
        if k and _ok(sent, off):
            return {"k": k, "from_end": False, "direction": direction, "raw": m.group(0)}
        if k:
            print(f"[ordinal] 忽略：序数修饰的不是目标（{m.group(0)!r}）")
            return None

    # "the last one" / "the last chair"
    if re.search(r"\bthe\s+last\b", q) or q.strip().startswith("last "):
        m = re.search(r"\bthe\s+last\b", q) or re.search(r"^last\b", q)
        sent, off = _sent_of2(q, m.start(), m.end())
        if _ok(sent, off):
            return {"k": "last", "from_end": True, "direction": direction, "raw": "last"}
        print("[ordinal] 忽略：序数修饰的不是目标（last）")
        return None

    # "in the middle"（无 k，取中位）——必须是组内中间
    if direction == "middle":
        if not _middle_means_group(q, class_tokens, core):
            print("[ordinal] 忽略：middle 指的是房间位置，不是组内顺序")
            return None
        return {"k": "middle", "from_end": False, "direction": "middle", "raw": "middle"}

    return None


def _sent_of2(q, start, end):
    """返回 (句子文本, match 在句内的偏移)。"""
    left = max(q.rfind(".", 0, start), q.rfind("!", 0, start), q.rfind("?", 0, start), q.rfind(";", 0, start))
    left = left + 1 if left != -1 else 0
    rights = [p for p in (q.find(".", end), q.find("!", end), q.find("?", end), q.find(";", end)) if p != -1]
    right = min(rights) if rights else len(q)
    return q[left:right].strip(), max(0, start - left)


def _sent_of(q, start, end):
    """取包含 [start,end) 的那一句（以 . ! ? ; 为界）。"""
    left = max(q.rfind(".", 0, start), q.rfind("!", 0, start), q.rfind("?", 0, start), q.rfind(";", 0, start))
    left = left + 1 if left != -1 else 0
    rights = [p for p in (q.find(".", end), q.find("!", end), q.find("?", end), q.find(";", end)) if p != -1]
    right = min(rights) if rights else len(q)
    return q[left:right].strip()



# --------------------------------------------------------------------------
# 候选几何统计
# --------------------------------------------------------------------------
def _mask_to_np(mask):
    """把 torch tensor / numpy / list 统一成 2D bool numpy 数组。"""
    if mask is None:
        return None
    if hasattr(mask, "detach"):
        mask = mask.detach()
    if hasattr(mask, "cpu"):
        mask = mask.cpu()
    if hasattr(mask, "numpy"):
        mask = mask.numpy()
    arr = np.asarray(mask)
    while arr.ndim > 2:
        arr = arr[0]
    if arr.ndim != 2:
        return None
    return arr > 0.5 if arr.dtype != bool else arr


def _iter_masks(results):
    """兼容两种 results 结构，产出 (id, mask)：

    1) SAM3 原始输出：dict，含 'masks'，形状 [N, H, W]
    2) 列表：每项是 dict 或对象，带 'masks' 字段
    """
    if results is None:
        return
    if isinstance(results, dict):
        masks = results.get("masks")
        if masks is None:
            return
        n = len(masks) if hasattr(masks, "__len__") else 0
        for i in range(n):
            yield i, masks[i]
        return
    if isinstance(results, (list, tuple)):
        for i, r in enumerate(results):
            if isinstance(r, dict):
                yield i, r.get("masks")
            else:
                yield i, getattr(r, "masks", None)


def candidate_stats(results):
    """计算每个候选的 (id, 面积, 质心 u/v, 包围盒)。

    返回列表，每项: {"id", "area", "u", "v", "x0","x1","y0","y1", "valid"}
    """
    out = []
    for i, raw in _iter_masks(results):
        m = _mask_to_np(raw)
        if m is None or m.sum() == 0:
            out.append({"id": i, "area": 0, "u": None, "v": None, "valid": False})
            continue
        ys, xs = np.nonzero(m)
        out.append({
            "id": i,
            "area": float(m.sum()),
            "u": float(xs.mean()),
            "v": float(ys.mean()),
            "x0": float(xs.min()), "x1": float(xs.max()),
            "y0": float(ys.min()), "y1": float(ys.max()),
            "valid": True,
        })
    return out


def rank_ids(stats, direction, reverse=False):
    """按方向对有效候选排序，返回 id 列表。

    left  -> u 小的在前
    right -> u 大的在前
    front -> 面积大的在前（近大远小，粗略代理）
    back  -> 面积小的在前
    middle-> 先按 u 排序，调用方取中位
    """
    valid = [s for s in stats if s.get("valid")]
    if not valid:
        return []
    if direction == "left":
        key = lambda s: s["u"]
    elif direction == "right":
        key = lambda s: -s["u"]
    elif direction == "front":
        key = lambda s: -s["area"]
    elif direction == "back":
        key = lambda s: s["area"]
    else:  # middle / None
        key = lambda s: s["u"]
    ordered = sorted(valid, key=key, reverse=reverse)
    return [s["id"] for s in ordered]


def pick_ordinal(stats, spec):
    """按序数需求挑一个 id；无法确定时返回 None。"""
    if not spec:
        return None
    valid = [s for s in stats if s.get("valid")]
    if len(valid) < 2:
        return None  # 只有一个候选时无需消歧

    direction = spec.get("direction")
    if direction is None:
        # 没有方向就没法排序（"the second chair" 这类交给 VLM）
        return None

    order = rank_ids(stats, direction)
    if not order:
        return None
    k = spec.get("k")

    if k == "middle":
        return order[len(order) // 2]
    if k == "last":
        return order[-1]
    if not isinstance(k, int) or k < 1:
        return None
    if k > len(order):
        return None  # 序数超出候选数，交给 VLM 判断
    if spec.get("from_end"):
        return order[-k]      # "second to last" -> 倒数第二个
    return order[k - 1]


# --------------------------------------------------------------------------
# 约束清单（方案 2）
# --------------------------------------------------------------------------
def build_checklist(parsed_query, query=""):
    """把 parsed_query 拆成可逐条核对的约束。"""
    items = []
    if isinstance(parsed_query, str):
        try:
            parsed_query = json.loads(parsed_query)
        except Exception:
            parsed_query = {"raw": parsed_query}
    if not isinstance(parsed_query, dict):
        parsed_query = {}

    tc = parsed_query.get("target_class")
    if tc:
        items.append(f"category is '{tc}'")

    for key in ("attributes", "attribute", "appearance"):
        v = parsed_query.get(key)
        if v:
            if isinstance(v, (list, tuple)):
                items.extend([f"has attribute: {x}" for x in v if x])
            else:
                items.append(f"has attribute: {v}")

    for key in ("conditions", "condition", "relations", "relation", "spatial_relations"):
        v = parsed_query.get(key)
        if v:
            if isinstance(v, (list, tuple)):
                items.extend([f"spatial/relational condition: {x}" for x in v if x])
            else:
                items.append(f"spatial/relational condition: {v}")

    # 序数也作为一条硬约束
    _tc = parsed_query.get("target_class") if isinstance(parsed_query, dict) else None
    spec = detect_ordinal(query, _tc)
    if spec:
        d = spec.get("direction") or "image"
        k = spec.get("k")
        if k == "last":
            items.append(f"is the LAST such object counting from {d}")
        elif k == "middle":
            items.append(f"is the MIDDLE one of the group (direction {d})")
        else:
            items.append(f"is the #{k} such object counting from {d}")

    return items


_JSON_HINT = re.compile(r"\{.*\}", re.S)


def extract_json(text):
    """从模型输出里尽力抠出 JSON。"""
    if not text:
        return None
    text = text.strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.M).strip()
    try:
        return json.loads(text)
    except Exception:
        pass
    m = _JSON_HINT.search(text)
    if not m:
        return None
    blob = m.group(0)
    # 逐步收缩右括号，容忍多余文字
    for end in range(len(blob), 1, -1):
        try:
            return json.loads(blob[:end])
        except Exception:
            continue
    return None


def score_verdicts(data, n_constraints):
    """给定模型输出的逐候选判定，返回 [(score, id)] 降序。

    约定格式：
      {"candidates": [{"id": 0, "verdicts": ["yes","no"], "evidence": "..."}], "chosen": 2}
    score = 满足条数；class 匹配不合格的直接重罚。
    """
    pairs = []
    if not isinstance(data, dict):
        return pairs
    cands = data.get("candidates")
    if not isinstance(cands, list):
        return pairs
    for c in cands:
        if not isinstance(c, dict):
            continue
        cid = c.get("id", c.get("ID"))
        try:
            cid = int(str(cid).strip())
        except Exception:
            continue
        verdicts = c.get("verdicts") or c.get("checks") or []
        if isinstance(verdicts, str):
            verdicts = [verdicts]
        yes = 0
        for v in verdicts:
            vs = str(v).strip().lower()
            if vs in ("yes", "y", "true", "pass", "matched", "符合", "是"):
                yes += 1
        # 清单第 1 条恒为“类别”——类别不符直接判为不合格，避免“部分满足”压过类别正确的候选
        first = str(verdicts[0]).strip().lower() if verdicts else ""
        score = -1.0 if first and first not in ("yes", "y", "true", "pass") else float(yes)
        pairs.append((score, cid))
    pairs.sort(key=lambda x: (-x[0], x[1]))
    return pairs


# --------------------------------------------------------------------------
# 提示词
# --------------------------------------------------------------------------
VERIFY_SYSTEM_PROMPT = """You are a meticulous 3D visual grounding assistant.
The image contains one or more candidate objects, each annotated with a numeric ID and a bounding box.

Your job is NOT to guess quickly. You must compare ALL candidates before answering.

Rules:
1. Read the checklist of constraints derived from the user's description.
2. For EVERY candidate ID in the image, judge each constraint one by one: "yes" or "no".
   - Be strict about ordinal / counting constraints. Do not hand-wave them.
3. Output ONLY JSON, no prose, in exactly this schema:
{
  "candidates": [
    {"id": 0, "verdicts": ["yes", "no", "yes"], "evidence": "short justification"}
  ],
  "chosen": 0
}
The order of "verdicts" MUST follow the checklist order. Never omit a candidate.
If two candidates both fit, say why you broke the tie inside "evidence" of the chosen one.
"""


def build_verify_user_prompt(query, parsed_query, checklist, candidate_ids):
    lines = []
    lines.append(f'Description: "{query}"')
    lines.append("")
    lines.append("Parsed query:")
    lines.append(json.dumps(parsed_query, ensure_ascii=False) if not isinstance(parsed_query, str) else parsed_query)
    lines.append("")
    lines.append("Checklist (judge each candidate against every item, in this exact order):")
    for i, c in enumerate(checklist, 1):
        lines.append(f"  {i}. {c}")
    lines.append("")
    lines.append(f"Candidate IDs visible in the image: {candidate_ids}")
    lines.append(f"There are {len(checklist)} constraints, so each candidate needs exactly "
                 f"{len(checklist)} verdicts.")
    lines.append("")
    lines.append("Return the JSON only.")
    return "\n".join(lines)


VERIFY_SELFCHECK_PROMPT = """You previously chose candidate ID {chosen} as the target.
Check it once more, strictly:
{checklist_block}

Answer ONLY JSON: {{"violated": true/false, "which": "the constraint text if violated else empty",
"better_candidate": <id or null>}}
"""


# --------------------------------------------------------------------------
# 主入口
# --------------------------------------------------------------------------
def _ask_json(client, image_path, sys_prompt, user_prompt, retries=2):
    messages = [
        {"role": "system", "content": [{"type": "text", "text": sys_prompt}]},
        {"role": "user", "content": [
            {"type": "image", "image": image_path},
            {"type": "text", "text": user_prompt},
        ]},
    ]
    last = None
    for _ in range(retries):
        out = client.response(messages)
        last = out
        data = extract_json(out)
        if data:
            return data
    print(f"[disambig] 模型输出无法解析为 JSON，原始输出前 200 字：{str(last)[:200]}")
    return None


def identify_target_id(client, image_path, results, query, parsed_query,
                       n_votes=1, log_path=None, report_extra=None):
    """返回选中的候选 id；无法判断时返回 None（调用方回退原逻辑）。

    模式（环境变量 TAB_DISAMBIG_MODE）：
      both      —— 几何序数 + 清单校验（默认）
      geo       —— 只用几何序数排序；无明确序数时返回 None（走原始逻辑）
      checklist —— 只用清单校验
    """
    mode = os.environ.get("TAB_DISAMBIG_MODE", "both").strip().lower()
    stats = candidate_stats(results)
    valid_ids = [s["id"] for s in stats if s.get("valid")]
    if len(valid_ids) <= 1:
        return valid_ids[0] if valid_ids else None

    _tc = parsed_query.get("target_class") if isinstance(parsed_query, dict) else None
    spec = detect_ordinal(query, _tc)

    # geo 模式下没有序数需求 -> 不干预，交给原始逻辑
    if mode == "geo" and not spec:
        return None

    checklist = build_checklist(parsed_query, query)
    if not checklist:
        checklist = [f"matches the description: {query}"]

    report = {
        "query": query,
        "n_candidates": len(valid_ids),
        "candidate_ids": valid_ids,
        "candidate_stats": stats,
        "ordinal_spec": spec,
        "checklist": checklist,
    }

    # ---------- 方案 2：清单校验 + 多次投票 ----------
    choices = []
    per_vote = []
    if mode in ("both", "checklist"):
        user_prompt = build_verify_user_prompt(query, parsed_query, checklist, valid_ids)
        for v in range(max(1, int(n_votes))):
            data = _ask_json(client, image_path, VERIFY_SYSTEM_PROMPT, user_prompt)
            if not data:
                continue
            pairs = score_verdicts(data, len(checklist))
            per_vote.append({"vote": v, "pairs": pairs, "chosen_by_model": data.get("chosen")})
            if pairs:
                choices.append(pairs[0][1])
            elif data.get("chosen") is not None:
                try:
                    choices.append(int(data["chosen"]))
                except Exception:
                    pass

    vlm_pick = None
    if choices:
        # 多数票；平票取出现更早的（列表顺序即打的顺序）
        counts = {}
        for c in choices:
            counts[c] = counts.get(c, 0) + 1
        vlm_pick = max(counts.items(), key=lambda kv: (kv[1], -choices.index(kv[0])))[0]

    # ---------- 方案 1：序数几何排序 ----------
    geo_pick = pick_ordinal(stats, spec) if spec else None

    # ---------- 融合决策 ----------
    final = None
    reason = ""
    use_geo = mode in ("both", "geo") and geo_pick is not None
    if use_geo and spec.get("direction") in ("left", "right", "middle"):
        # 序数 + 明确方向：几何排序可信度最高（模型数不清）
        final = geo_pick
        reason = f"ordinal geometry (k={spec.get('k')}, dir={spec.get('direction')})"
        if vlm_pick is not None and vlm_pick != geo_pick:
            reason += f"; VLM agreed=False (VLM said {vlm_pick})"
    elif vlm_pick is not None:
        final = vlm_pick
        reason = f"constraint checklist (votes={len(choices)})"
        if use_geo and geo_pick != vlm_pick:
            final = geo_pick
            reason += f"; overridden by geometry {geo_pick}"
    elif use_geo:
        final = geo_pick
        reason = "ordinal geometry (no valid VLM verdict)"

    if final is None:
        report["result"] = None
        report["reason"] = "no decision"
        report["mode"] = mode
        _dump(report, log_path)
        return None

    # ---------- 自检（仅清单模式下有意义）----------
    violated = None
    if final is not None and mode in ("both", "checklist"):
        block = "\n".join([f"{i}. {c}" for i, c in enumerate(checklist, 1)])
        sc_prompt = VERIFY_SELFCHECK_PROMPT.format(chosen=final, checklist_block=block)
        sc = _ask_json(client, image_path, VERIFY_SYSTEM_PROMPT, sc_prompt, retries=1)
        if isinstance(sc, dict) and sc.get("violated") is True:
            alt = sc.get("better_candidate")
            violated = sc.get("which")
            try:
                alt = int(str(alt).strip()) if alt is not None else None
            except Exception:
                alt = None
            if alt is not None and alt != final and alt in valid_ids:
                report["selfcheck_override"] = {"from": final, "to": alt, "violated": violated}
                final = alt
                reason += f"; self-check moved to {alt}"

    report["vlm_pick"] = vlm_pick
    report["geo_pick"] = geo_pick
    report["votes"] = per_vote
    report["result"] = final
    report["reason"] = reason
    report["selfcheck_violated"] = violated
    if report_extra:
        report.update(report_extra)
    _dump(report, log_path)
    return final


def _dump(report, path):
    if not path:
        return
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=1, default=str)
    except Exception as e:
        print("[disambig] 写报告失败:", e)
