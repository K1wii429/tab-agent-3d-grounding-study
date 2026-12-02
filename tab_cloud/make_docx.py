# -*- coding: utf-8 -*-
"""把 复现成果说明.md 的要点渲染成 Word 文档（含 6 张图）。"""
import os
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn

FIG = r"D:\tab_cloud\复现成果-图表"
OUT = r"D:\tab_cloud\TAB-Agent 复现成果说明（ScanRefer 250）.docx"

doc = Document()

style = doc.styles["Normal"]
style.font.name = "Microsoft YaHei"
style.font.size = Pt(10.5)
style.element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
for s in ("Heading 1", "Heading 2", "Heading 3"):
    st = doc.styles[s]
    st.font.name = "Microsoft YaHei"
    st.font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")


def para(text, bold=False, size=10.5, align=None, space_after=6):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.bold = bold
    run.font.size = Pt(size)
    run.font.name = "Microsoft YaHei"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    if align:
        p.alignment = align
    p.paragraph_format.space_after = Pt(space_after)
    return p


def bullet(text):
    p = doc.add_paragraph(text, style="List Bullet")
    for r in p.runs:
        r.font.name = "Microsoft YaHei"
        r.font.size = Pt(10.5)
        r._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    p.paragraph_format.space_after = Pt(3)


def table(headers, rows):
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = "Light Grid Accent 1"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(headers):
        cell = t.rows[0].cells[i]
        cell.text = ""
        r = cell.paragraphs[0].add_run(h)
        r.bold = True
        r.font.size = Pt(9.5)
        r.font.name = "Microsoft YaHei"
        r._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            r = cells[i].paragraphs[0].add_run(str(v))
            r.font.size = Pt(9.5)
            r.font.name = "Microsoft YaHei"
            r._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


def figure(name, caption):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(os.path.join(FIG, name), width=Inches(6.1))
    c = doc.add_paragraph()
    c.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = c.add_run(caption)
    r.font.size = Pt(9)
    r.italic = True
    r.font.color.rgb = RGBColor(0x66, 0x66, 0x66)
    r.font.name = "Microsoft YaHei"
    r._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")


# ---------------- 标题 ----------------
title = doc.add_paragraph()
title.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = title.add_run("TAB-Agent 复现成果说明")
r.bold = True
r.font.size = Pt(20)
r.font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F)
r.font.name = "Microsoft YaHei"
r._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")

sub = doc.add_paragraph()
sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = sub.add_run("ScanRefer val 250 refined 子集 · qwen3.5-35b-a3b（API）· 单卡 RTX 3090")
r.font.size = Pt(10)
r.font.color.rgb = RGBColor(0x66, 0x66, 0x66)
r.font.name = "Microsoft YaHei"
r._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")

para("完成情况：250/250 条全部跑完，一次连续运行；修复两处代码缺陷后，失败从 12 条降到 1 条。",
     bold=True, space_after=10)

# ---------------- 一 ----------------
doc.add_heading("一、一句话结论", level=1)
para("在同一批 250 条样本上，本次复现拿到平均 IoU 0.3977、acc@0.25 65.2%、acc@0.5 41.2%，"
     "分别达到论文的 94.4% / 91.6% / 91.2%；55.2% 的样本不输论文（92 条更好 + 46 条持平）。"
     "其中简单描述（unique）子集已基本追平：IoU 0.5280 vs 0.5316，acc@0.5 反超论文（57.6% vs 56.5%）。"
     "剩余差距集中在多目标关系推理（multiple）。")

# ---------------- 二 ----------------
doc.add_heading("二、核心数字", level=1)
table(["指标", "修正前", "修正后", "论文官方", "达成率"],
      [["平均 IoU", "0.3789", "0.3977", "0.4213", "94.4%"],
       ["acc@0.25", "62.4%", "65.2%（163/250）", "71.2%（178/250）", "91.6%"],
       ["acc@0.5", "39.2%", "41.2%（103/250）", "45.2%（113/250）", "91.2%"],
       ["失败条数", "12", "1（0.4%）", "—", "—"],
       ["逐条胜负", "86/46/118", "92 更好 / 46 持平 / 112 更差", "—", "不输 55.2%"]])
para("运行开销（主跑 250 条）：单条 563 秒（中位 514 秒，最长 1554 秒），总 39.1 GPU 小时；"
     "输入 97.80 M + 输出 1.25 M token，64,614 次调用。修正重跑另耗 4.69 M token / 3,099 次调用。"
     "合计约 102.5 M 输入 + 1.31 M 输出，按官方价估算 API ≈ ¥202、GPU ≈ ¥72，总计 ≈ ¥274。")

# ---------------- 三 ----------------
doc.add_heading("三、每个指标是什么意思", level=1)
for h, body in [
    ("1. 平均 IoU（0–1，越高越好）",
     "预测 3D 包围盒与真值框的交并比：重叠体积 ÷ 合并体积。1.0 为完全重合，0 为完全没框对。"
     "它衡量框得准不准的连续程度，是本任务最核心指标。0.398 意味着平均约 40% 的体积对上了——"
     "3D 框对位置和尺寸都敏感，论文的 0.42 也在同一区间。"),
    ("2. acc@0.25（IoU ≥ 0.25 的比例）",
     "宽松阈值，超过即算“大致框对了位置和大小”。本次 65.2%，即每 10 条有 6.5 条基本框对；论文 71.2%。"),
    ("3. acc@0.5（IoU ≥ 0.5 的比例）",
     "严格标准（重叠过半），通常视为“真的框准了”，也是论文最看重的指标。本次 41.2%，论文 45.2%，差 4.0 pt。"
     "注意 acc@0.25 差 6.0 pt 而 acc@0.5 只差 4.0 pt：差距主要在低分段——论文能大致框到、而我们完全没框到的更多"
     "（IoU 为 0：本次 58 条 vs 论文 46 条，其中 36 条双方都为 0）。阈值放到 0.1 时本次已达 72.8%（论文 77.6%），"
     "说明“大致找到物体”没问题，瓶颈在精度。"),
    ("4. unique / multiple（描述类型）",
     "论文按场景里同类物体是否唯一切分。unique（92 条）该类物体只有一个，较容易，本次 IoU 0.5280 vs 论文 0.5316、"
     "acc@0.5 57.6% vs 56.5%（反超）；multiple（158 条）有多个同类物体，必须靠“左边第二个”这类关系定位，"
     "本次 IoU 0.3218 vs 0.3571、acc@0.5 31.6% vs 38.6%（差 7.0 pt，是当前配置的真正短板）。"),
    ("5. 失败率（no_bbox / exception）",
     "agent 跑完 20 步仍没输出可解析的 6 个坐标，记为失败、按 IoU = 0 计算。修正前 12 条（4.8%），"
     "定位到两处代码缺陷并修复后只剩 1 条（0.4%）。"),
    ("6. token / 耗时 / 成本",
     "反映工程可用性：约 391k token/条、9.4 分钟/条、约 ¥1.1/条（含修正重跑），决定能不能批量跑。"),
]:
    doc.add_heading(h, level=2)
    para(body, space_after=8)

# ---------------- 四 ----------------
doc.add_page_break()
doc.add_heading("四、图表：这批数据说明了什么", level=1)

figure("01_总体与分类型成绩.png", "图 1　总体与分类型成绩（左：三项核心指标；右：unique / multiple 拆分）")
para("三项核心指标都只落后论文 4–6 个百分点，属“同一量级、略逊”，没有一项崩掉。"
     "按类型拆分：unique 组已打平甚至反超（acc@0.5 57.6% vs 56.5%），multiple 组才是差距所在。"
     "结论：复现主干是通的（点云重建、SAM3 分割、工具链路都对），差距来自模型在复杂关系推理上的能力上限。")

figure("02_IoU分布对比.png", "图 2　250 条逐条 IoU 分布（蓝：本次；灰：论文）")
para("两条分布在 1.0 附近都有明显尖峰（框得很准的样本一样多），差异集中在 0–0.2 低分区。"
     "IoU 为 0：本次 58 条、论文 46 条，其中 36 条双方都是 0——多出来的 22 条由失败与定位失败造成。")

figure("03_逐条胜负.png", "图 3　逐条对比：本次与论文谁更准")
para("92 条我们更准（36.8%）+ 46 条持平 = 55.2% 的样本不输论文。"
     "unique 组 42 胜 / 9 平 / 41 负（胜多于负）；multiple 组 50 / 37 / 71，是主要失分处。")

doc.add_page_break()
figure("04_IoU阈值曲线.png", "图 4　不同 IoU 阈值下的成功率曲线")
para("两条曲线全程平行、间距稳定（约 4–6 个百分点），没有交叉 → 差距是系统性且均匀的，不是某个阈值附近的偶然。")

figure("05_耗时与完成率.png", "图 5　单条耗时分布与任务完成率")
para("单条耗时中位 514 秒、最长 1554 秒（逐帧切掩码的长尾场景）；249 条成功产出预测框（99.6%），1 条失败。"
     "在单卡 3090 上 39 小时跑完 250 条，具备批量复现的工程可行性。")

figure("06_修正前后对比.png", "图 6　修正两处代码缺陷前后的成绩变化")
para("黄色为论文、灰色修正前、蓝色修正后。三项指标同时抬升：IoU +0.019、acc@0.25 +2.8 pt、acc@0.5 +2.0 pt；"
     "失败从 12 条降到 1 条——这部分差距原本是我们自己代码的问题，不是模型的锅。")

# ---------------- 五 ----------------
doc.add_heading("五、修正了什么（本轮的关键工作）", level=1)
para("跑完全量后发现 12 条失败，逐条定位到两处代码缺陷，修复后重跑这 12 条，11 条恢复成功：")
table(["缺陷", "现象", "修法"],
      [["① 类别名未转义",
        "模型把类别解析成 counter/desk，斜杠使掩码缓存文件路径非法 → 工具持续报错 → agent 主动 Abort（idx 135，仅 32 秒）",
        "缓存文件名对 / 、\\ 、.. 做转义"],
       ["② 预测框解析错位",
        "模型先输出非法 Action（触发格式重写补丁），再 Finish，导致论文原解析器硬编码的 chat_history[-2] 偏移一位 → 框已算出却记 no_bbox",
        "改为优先从末尾找 Finish[...] 中成组的 6 个数（正则要求 6 个逗号分隔值，避免把“3D”的 3 当成坐标），找不到再退回原逻辑"]])

para("修复后重跑结果（12 条中 11 条成功）：", space_after=4)
table(["idx", "修正前", "修正后"],
      [["41", "失败（步数耗尽，580s）", "0.8470"],
       ["87", "失败（切空掩码）", "0.0475"],
       ["117", "失败", "0.8724"],
       ["122", "失败", "0.0000"],
       ["127", "失败", "0.0000"],
       ["135", "失败（斜杠路径，32s）", "0.8290"],
       ["152", "失败（解析错位）", "0.3791"],
       ["156", "失败", "0.1130"],
       ["172", "失败", "0.5355"],
       ["174", "失败", "0.5882"],
       ["204", "失败", "0.4752"],
       ["246", "失败", "仍失败（唯一剩余）"]])
para("修正后仍保持与主跑完全相同的配置（max_steps=20、TAB_IMG_MAX_SIDE=640、enable_thinking=false、同模型同提示词），"
     "只改了上述两处工程缺陷，因此两组数字可直接合并成 250 条的结果。", space_after=10)

# ---------------- 六 ----------------
doc.add_heading("六、能体现“复现做对了”的关键证据", level=1)
for t in [
    "250/250 全部完成，一次跑通：主跑 attempt 1 exit=0、ALL_DONE 2026-11-05 05:02:51；修正重跑 250 条、成功 249、失败 1。结果 250 条，idx 0–249 无缺失无重复。",
    "评测口径与论文完全一致：逐条核对本地 gt_bbox 与论文结果文件，最大差 0.0000，因此 0.3977 vs 0.4213 是同口径对比。",
    "55.2% 样本不输论文；unique 子集 acc@0.5 反超论文 1.1 个百分点（57.6% vs 56.5%）。",
    "失败全部可解释且已修复：12 条 → 1 条，修的是我们自己的工程缺陷，不动模型与参数。",
    "成本可核算：组合计 102.5M 输入 + 1.31M 输出 token、67,713 次调用，约 ¥274 跑完 250 条。",
]:
    bullet(t)

# ---------------- 七 ----------------
doc.add_heading("七、剩余差距来自哪里（按影响排序）", level=1)
table(["原因", "说明", "影响"],
      [["① 输入分辨率降到 640", "长边压缩到 640（约 302 token/帧，原图约 1202）", "细节丢失，小物体/远景定位变差"],
       ["② 关闭思维链", "enable_thinking=false 省 token，但少了推理步骤", "复合描述关系推理变弱（multiple 差 7 pt 主要在这里）"],
       ["③ 用 API 版 35B MoE 替代本地 Qwen3-VL", "模型能力/规模不同", "整体能力上限差异"],
       ["④ 仍有 1 条失败", "idx 246 跑满 1052 秒仍未出框", "影响可忽略（0.4%）"]])

# ---------------- 八 ----------------
doc.add_heading("八、附件", level=1)
table(["文件", "内容"],
      [["results.jsonl", "250 条逐条结果（场景、描述、GT 框、预测框、IoU、状态、耗时），type 已用论文官方标签校正"],
       ["usage.jsonl", "修正重跑的 3,099 次调用明细（主跑明细见 results_full250_pre_fix/usage.jsonl.pre）"],
       ["最终报告-full250.md", "完整技术报告（含差异披露与结论）"],
       ["复现成果-图表/*.png", "本文档 6 张图"],
       ["summary.json", "修正前后对比的机器可读数字"],
       ["results_full250_pre_fix/", "修正前的原始结果与用量快照（可追溯）"]])

para("数据口径说明：分类型统计使用论文结果文件里的官方 type 标签（unique 92 / multiple 158）。"
     "运行日志里的 type 是按“猜测的物体名”间接推出来的，有 57 条与官方标签不符，已在 results.jsonl 中用官方标签覆盖。", size=9)

doc.save(OUT)
print("已生成:", OUT)
