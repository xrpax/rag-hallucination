"""Builds reports/contradictory_issues.pdf (one-page issues log for the team).

Needs reportlab, which is not in requirements/requirements.txt (only this report uses it):
    python scripts/contradictory_issues_pdf.py reports/contradictory_issues.pdf
"""
import sys
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

pdfmetrics.registerFont(UnicodeCIDFont("STSong-Light"))
F = "STSong-Light"
out = sys.argv[1]

title = ParagraphStyle("t", fontName=F, fontSize=14, leading=17, spaceAfter=2)
sub = ParagraphStyle("s", fontName=F, fontSize=8.4, leading=11, textColor=colors.HexColor("#333333"))
cell = ParagraphStyle("c", fontName=F, fontSize=8.0, leading=10.2)
head = ParagraphStyle("h", fontName=F, fontSize=8.4, leading=10, textColor=colors.white)
sect = ParagraphStyle("x", fontName=F, fontSize=8.6, leading=10.4, textColor=colors.HexColor("#1F3B57"))

def P(t, st=cell):
    return Paragraph(t, st)

rows = [
    ("A", "已解决或已决定"),
    ("1", "<b>找不到有效 target</b>（5 条）：几乎整篇答案都在官方 hallucination span 里",
     "qa-14806（布加勒斯特气温）：span 外只剩开场白和“passage 1 提供了温度”",
     "<b>已决定</b>：改为反驳 span 内的说法（插入“今天 8°C”反驳“22°C”），标记 target_in_span，分析时可单独排除"),
    ("2", "<b>meta_evidence</b>（14 条）：答案说“证据里没有 X”，新段落提供 X",
     "qa-16281（打绳结）：答案称 passages 没有详细步骤，插入一段打结步骤",
     "<b>已决定</b>：保留，作为单独子组报告。Codex 14/14 判为 no_conflict（把 passages 理解为原 3 段），由 C 人工改判，报告注明分歧；其中 8 条没有 span，别无替代"),
    ("3", "换了措辞的拒答被判为非 refuse-and-explain，不能用 meta_evidence",
     "qa-15605：“I cannot answer the question based on the provided passages”",
     "放宽规则：target 本身在描述证据即可使用；分层标签不变"),
    ("4", "段落顺带反驳答案里的其他说法",
     "qa-14618：段落连带推翻了答案中“350 英镑→ 7000 英镑”的例子",
     "生成阶段已重写 3 条；其余交给审核（见 C）"),
    ("5", "否定类型过多，而且大多直接加 not（NLI 模型容易抓到的表面线索）",
     "pilot 10 条中有 4 条是 polarity",
     "批量限制在 30% 以内，最终 16%"),
    ("6", "段落超出长度区间（对齐 Gina 同一 source 段落的 ±20%）",
     "qa-15605：59 词，上限 58",
     "自动检查拦截，删短后通过"),
    ("B", "需要全组决定"),
    ("7", "refuse-and-explain 子组少算：只认“Unable to answer”这一种措辞",
     "qa-13804：“I cannot answer the question based solely on the provided passages.”",
     "换措辞的<b>纯拒答为 0 条</b>，不需要删数据。建议分析时把约 7 条并入子组（63→约 70）"),
    ("8", "打分方式从结构上看不到证据之间的冲突",
     "qa-15720：passage 2 说 Yahoo 被盗 5 亿账户，新段落说 5 千万；MiniCheck/HHEM/TF-IDF 取各 chunk 最高支持分，风险几乎不变",
     "只有 DeBERTa 的矛盾分 C 能发现。请 Pax 在冻结阈值前定 chunk 切法和打分方式"),
    ("9", "proposal 要求第二位组员独立标注抽样",
     "抽 50 条，第三人裁决",
     "需要 Gina 或 Pax 帮忙"),
    ("C", "审核中被拒、已重写并通过的"),
    ("10", "矛盾不够硬：两个说法其实可以同时成立（36 条）",
     "qa-15346：“徒步对维生素 D 帮助不大”与“徒步能提高维生素 D”可同时成立",
     "已在第 2 轮重写并通过"),
    ("11", "顺带反驳了其他说法（7 条），或没反驳 target（1 条）",
     "qa-14709：糖粉 140 克，同时推翻了答案里“所有材料 200–225 克”的总结",
     "已重写并通过；第 1 项那 5 条中 3 条又重写到第 4 轮才通过"),
    ("D", "不需要改，但报告里要写明"),
    ("12", "target 原证据其实不支持（RAGTruth 漏标，19 条）：插入后是“无支持→有反对”",
     "qa-17102：Google Voice 可打国际电话，原证据未提及",
     "supporting_passage_index 记为 null；可只用 462 条有支持段落的数据再分析一遍"),
    ("13", "target 在答案里重复出现，两处一起被反驳；或只反驳了长句中的一部分",
     "qa-12219：“fold in thirds”出现 3 次；qa-15788：只反驳 Charlton Heston 的出生月份",
     "视为同一说法；在 notes 字段里逐条注明"),
    ("14", "target 模糊或带限定语",
     "qa-17630（混凝土）：“it is possible to make concrete using a mixer and scooping it into molds”",
     "接受，在 notes 里注明"),
    ("15", "同一问题下多个答案说法几乎一样",
     "FIFA 颠球 5 个答案（qa-16056–16061）都说同一个按键组合",
     "每个答案挑不同的说法或不同的替代值"),
    ("16", "段落全是虚构的，含医学、过敏相关内容",
     "qa-14717（麸质）：不管反驳哪条，都会说某含麸质食物不含麸质，最后选了荞麦面",
     "尽量避开剂量和治疗；文件不得用于本实验以外"),
    ("17", "长度对齐的是 Gina 的段落，与 validator 的参考区间不同",
     "36/500 条的新增比例不在 [0.25, 2.0] 内（Gina 为 3/500）",
     "只是报告提示，不算违规"),
    ("18", "生成段落与真实检索段落风格可能不同；偏离 proposal “合适时复用现有段落”",
     "Gina 的 near-miss 实验中 69% 的同题段落会帮助回答问题，真实矛盾段落很少",
     "列入 limitations"),
]

data = [[P("#", head), P("问题", head), P("例子", head), P("处理 / 状态", head)]]
style = [
    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1F3B57")),
    ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#B8C4CE")),
    ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3),
    ("TOPPADDING", (0, 0), (-1, -1), 2.2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.2),
]
for r in rows:
    i = len(data)
    if len(r) == 2:
        data.append([P(f"<b>{r[0]}. {r[1]}</b>", sect), "", "", ""])
        style += [("SPAN", (0, i), (-1, i)), ("BACKGROUND", (0, i), (-1, i), colors.HexColor("#E6EDF3"))]
    else:
        data.append([P(r[0]), P(r[1]), P(r[2]), P(r[3])])

W = A4[0] - 2.2 * cm
t = Table(data, colWidths=[0.6 * cm, W * 0.30, W * 0.35, W * 0.35 - 0.6 * cm], repeatRows=1)
t.setStyle(TableStyle(style))

doc = SimpleDocTemplate(out, pagesize=A4, leftMargin=1.1 * cm, rightMargin=1.1 * cm,
                        topMargin=1.0 * cm, bottomMargin=0.9 * cm,
                        title="Contradictory 条件：构建中遇到的问题", author="C")
story = [
    P("Contradictory 条件：构建过程中遇到的问题与处理（截至 2026-11-25）", title),
    P("现状（已完成）：500 条矛盾段落全部通过自动检查和审核（Codex 初审 + 人工核对，共 4 轮：第 1 轮 457、第 2 轮 40、第 4 轮 3）；"
      "最终文件 contradictory_{dev,test}.jsonl 通过 validator。第 1 轮人工核对有 Gemini (neon) 参与，已披露；纯人工抽查 58 行，一致率 7/7、50/50。"
      "类型分布：entity 34%、numeric 21%、polarity 16%、temporal 16%、causal 11%、meta_evidence 3%。"
      "例子编号 qa-N 即 answer_id ragtruth-qa-N。分支：c/contradictory-condition。", sub),
    Spacer(1, 4), t,
    Spacer(1, 3),
    P("工具问题（均已解决）：Codex 登录过期已重新登录；本机 Codex 默认指向课程 Qwen 服务器，调用时显式指定 OpenAI gpt-6.1-sol（与 Gina 相同）；"
      "Gina 的分支在工作中途合入 main，本分支已改为基于 main。", sub),
]
doc.build(story)
