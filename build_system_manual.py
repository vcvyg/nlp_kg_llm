from __future__ import annotations

from pathlib import Path
import csv
from collections import Counter

from PIL import Image, ImageDraw, ImageFont
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor


BASE = Path(__file__).resolve().parent
OUT_DIR = BASE / "output" / "documents"
ASSET_DIR = OUT_DIR / "assets"
OUT_DIR.mkdir(parents=True, exist_ok=True)
ASSET_DIR.mkdir(parents=True, exist_ok=True)

DOCX_PATH = OUT_DIR / "NLP知识图谱智能问答系统说明书.docx"

IMG_W, IMG_H = 1440, 900
FIG_W_CM = 15.2
FIG_H_CM = FIG_W_CM * IMG_H / IMG_W


def cn_font(size: int, bold: bool = False):
    candidates = [
        r"C:\Windows\Fonts\msyhbd.ttc" if bold else r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\simhei.ttf" if bold else r"C:\Windows\Fonts\simsun.ttc",
        r"C:\Windows\Fonts\Noto Sans SC Bold (TrueType).otf" if bold else r"C:\Windows\Fonts\Noto Sans SC (TrueType).otf",
    ]
    for c in candidates:
        if Path(c).exists():
            return ImageFont.truetype(c, size=size)
    return ImageFont.load_default()


def draw_centered_text(draw, box, text, font, fill, max_width=None, line_gap=8):
    x1, y1, x2, y2 = box
    lines = []
    if max_width:
        current = ""
        for ch in text:
            trial = current + ch
            if draw.textbbox((0, 0), trial, font=font)[2] <= max_width or not current:
                current = trial
            else:
                lines.append(current)
                current = ch
        if current:
            lines.append(current)
    else:
        lines = text.split("\n")
    line_heights = [draw.textbbox((0, 0), line, font=font)[3] - draw.textbbox((0, 0), line, font=font)[1] for line in lines]
    total_h = sum(line_heights) + line_gap * (len(lines) - 1)
    y = y1 + (y2 - y1 - total_h) / 2
    for line, h in zip(lines, line_heights):
        bbox = draw.textbbox((0, 0), line, font=font)
        tw = bbox[2] - bbox[0]
        draw.text((x1 + (x2 - x1 - tw) / 2, y), line, font=font, fill=fill)
        y += h + line_gap


def rounded_box(draw, box, fill, outline="#2f5597", radius=28, width=3):
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def arrow(draw, start, end, color="#2f5597", width=6):
    draw.line([start, end], fill=color, width=width)
    x1, y1 = start
    x2, y2 = end
    if abs(x2 - x1) >= abs(y2 - y1):
        sign = 1 if x2 > x1 else -1
        pts = [(x2, y2), (x2 - sign * 24, y2 - 14), (x2 - sign * 24, y2 + 14)]
    else:
        sign = 1 if y2 > y1 else -1
        pts = [(x2, y2), (x2 - 14, y2 - sign * 24), (x2 + 14, y2 - sign * 24)]
    draw.polygon(pts, fill=color)


def make_architecture_diagram(path: Path):
    img = Image.new("RGB", (IMG_W, IMG_H), "#f6f8fb")
    d = ImageDraw.Draw(img)
    title = cn_font(48, True)
    h1 = cn_font(32, True)
    body = cn_font(25)
    small = cn_font(21)

    d.text((70, 45), "NLP课程知识图谱智能问答系统总体框架", font=title, fill="#1f3a5f")
    d.rounded_rectangle((60, 120, 1380, 820), radius=36, outline="#d6deea", width=3, fill="#ffffff")

    left = [(105, 185, 410, 315), (105, 385, 410, 515), (105, 585, 410, 715)]
    mid = [(565, 185, 875, 315), (565, 385, 875, 515), (565, 585, 875, 715)]
    right = [(1030, 185, 1335, 315), (1030, 385, 1335, 515), (1030, 585, 1335, 715)]
    labels = [
        ("用户交互层", "Web图谱浏览\n自然语言提问"),
        ("服务接口层", "FastAPI接口\n/api/ask, /api/graph"),
        ("图谱存储层", "Neo4j图数据库\n节点/关系/属性"),
        ("问答理解层", "实体识别\n意图分类\nCypher生成"),
        ("数据构建层", "CSV实体关系\n清洗与扩展"),
        ("模型增强层", "LLM Adapter\n问答增强与兜底"),
        ("可视化展示", "全局图谱\n局部子图联动"),
        ("工程调度", "main.py一键流程\n日志与检查清单"),
        ("数据来源", "课程语料\n高质量知识库\n爬虫补充"),
    ]
    boxes = left + mid + right
    colors = ["#e7f0ff", "#eaf8f0", "#fff4dd", "#f0ebff", "#edf7f8", "#fff0f0", "#e7f0ff", "#eaf8f0", "#fff4dd"]
    for box, (a, b), color in zip(boxes, labels, colors):
        rounded_box(d, box, color)
        draw_centered_text(d, (box[0], box[1] + 14, box[2], box[1] + 54), a, h1, "#1f3a5f")
        draw_centered_text(d, (box[0] + 18, box[1] + 58, box[2] - 18, box[3] - 12), b, body, "#333333", max_width=250)

    for y in [250, 450, 650]:
        arrow(d, (425, y), (550, y))
        arrow(d, (890, y), (1015, y))
    arrow(d, (720, 330), (720, 370))
    arrow(d, (720, 530), (720, 570))
    d.text((100, 775), "说明：系统按“数据层-图谱层-服务层-展示层”解耦，兼顾课程设计可运行性与后续扩展。", font=small, fill="#5a6673")
    img.save(path)


def make_workflow_diagram(path: Path):
    img = Image.new("RGB", (IMG_W, IMG_H), "#f7faf7")
    d = ImageDraw.Draw(img)
    title = cn_font(48, True)
    h1 = cn_font(28, True)
    body = cn_font(22)
    d.text((70, 45), "知识图谱构建与问答处理流程", font=title, fill="#174c3c")
    d.rounded_rectangle((60, 120, 1380, 820), radius=36, outline="#c9ded5", width=3, fill="#ffffff")

    boxes = [
        (95, 260, 270, 420, "课程资料\n与术语库"),
        (330, 260, 505, 420, "实体设计\n11类节点"),
        (565, 260, 740, 420, "关系设计\n16类边"),
        (800, 260, 975, 420, "质量清洗\n端点校验"),
        (1035, 260, 1210, 420, "Neo4j\n图谱入库"),
        (625, 555, 800, 715, "KBQA\n问答服务"),
    ]
    fill = ["#e5f3ff", "#e8f7ec", "#fff3d6", "#f4ebff", "#e9f7f7", "#ffecec"]
    for idx, (x1, y1, x2, y2, label) in enumerate(boxes):
        rounded_box(d, (x1, y1, x2, y2), fill[idx], outline="#33776a", radius=24)
        draw_centered_text(d, (x1 + 12, y1 + 20, x2 - 12, y2 - 20), label, h1, "#243b53", max_width=135, line_gap=10)
    for i in range(4):
        arrow(d, (boxes[i][2] + 15, 340), (boxes[i + 1][0] - 15, 340), color="#33776a")
    arrow(d, (1122, 440), (760, 540), color="#33776a")
    arrow(d, (710, 555), (710, 440), color="#33776a")
    d.text((145, 505), "核心输入：nlp_knowledge_base.py、data_generator.py、crawler.py、ner_extractor.py", font=body, fill="#4b5563")
    d.text((145, 550), "核心输出：246个清洗实体、1678条规范关系、全局图谱、局部子图、自然语言问答答案", font=body, fill="#4b5563")
    d.text((145, 755), "处理原则：先保证实体与关系端点质量，再通过规则扩展和LLM增强补充长尾关系。", font=body, fill="#4b5563")
    img.save(path)


def normalize_existing_image(src: Path, dst: Path):
    img = Image.open(src).convert("RGB")
    if img.size != (IMG_W, IMG_H):
        img = img.resize((IMG_W, IMG_H), Image.LANCZOS)
    img.save(dst)


def read_csv_count(name: str):
    p = BASE / "data" / name
    with p.open("r", encoding="utf-8-sig", errors="replace", newline="") as f:
        rows = list(csv.DictReader(f))
    return rows


def set_run_font(run, size=10.5, bold=False, color=None, name="宋体"):
    run.font.name = name
    run._element.rPr.rFonts.set(qn("w:eastAsia"), name)
    run.font.size = Pt(size)
    run.font.bold = bold
    if color:
        run.font.color.rgb = RGBColor(*color)


def set_para_font(p, size=10.5, bold=False, color=None, name="宋体"):
    for run in p.runs:
        set_run_font(run, size=size, bold=bold, color=color, name=name)


def add_page_number(paragraph):
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for text in ["第 "]:
        r = paragraph.add_run(text)
        set_run_font(r, 9)
    fld = OxmlElement("w:fldSimple")
    fld.set(qn("w:instr"), "PAGE")
    run = OxmlElement("w:r")
    text = OxmlElement("w:t")
    text.text = "1"
    run.append(text)
    fld.append(run)
    paragraph._p.append(fld)
    r = paragraph.add_run(" 页")
    set_run_font(r, 9)


def shade_cell(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def set_cell_text(cell, text, bold=False, size=9.5, align=WD_ALIGN_PARAGRAPH.CENTER):
    cell.text = ""
    p = cell.paragraphs[0]
    p.alignment = align
    r = p.add_run(str(text))
    set_run_font(r, size=size, bold=bold)
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER


def style_table(table, header_fill="D9EAF7"):
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"
    for i, row in enumerate(table.rows):
        for cell in row.cells:
            for p in cell.paragraphs:
                p.paragraph_format.space_after = Pt(0)
                p.paragraph_format.line_spacing = 1.15
                set_para_font(p, size=9.2)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            if i == 0:
                shade_cell(cell, header_fill)
                for p in cell.paragraphs:
                    for run in p.runs:
                        run.font.bold = True


def add_title(doc, text, size=16, before=10, after=6):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(before)
    p.paragraph_format.space_after = Pt(after)
    r = p.add_run(text)
    set_run_font(r, size=size, bold=True, name="黑体")
    return p


def add_body(doc, text, first_indent=True):
    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = Cm(0.74) if first_indent else None
    p.paragraph_format.line_spacing = 1.25
    p.paragraph_format.space_after = Pt(4)
    r = p.add_run(text)
    set_run_font(r, size=10.5)
    return p


def add_caption(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(8)
    r = p.add_run(text)
    set_run_font(r, size=9.5, bold=False)


def add_figure(doc, img_path: Path, caption: str):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    shape = run.add_picture(str(img_path), width=Cm(FIG_W_CM), height=Cm(FIG_H_CM))
    add_caption(doc, caption)
    return shape


def add_rows_table(doc, headers, rows, widths=None):
    table = doc.add_table(rows=1, cols=len(headers))
    for i, h in enumerate(headers):
        set_cell_text(table.rows[0].cells[i], h, bold=True)
    for row in rows:
        cells = table.add_row().cells
        for i, val in enumerate(row):
            align = WD_ALIGN_PARAGRAPH.LEFT if i == len(row) - 1 or len(str(val)) > 12 else WD_ALIGN_PARAGRAPH.CENTER
            set_cell_text(cells[i], val, size=9.0, align=align)
    if widths:
        for row in table.rows:
            for idx, width in enumerate(widths):
                row.cells[idx].width = Cm(width)
    style_table(table)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return table


def build_doc():
    arch = ASSET_DIR / "fig-architecture.png"
    flow = ASSET_DIR / "fig-workflow.png"
    overview = ASSET_DIR / "fig-kg-overview.png"
    qa = ASSET_DIR / "fig-qa-subgraph.png"
    make_architecture_diagram(arch)
    make_workflow_diagram(flow)
    normalize_existing_image(BASE / "docs" / "assets" / "knowledge-graph-overview.png", overview)
    normalize_existing_image(BASE / "docs" / "assets" / "qa-transformer-subgraph.png", qa)

    entity_rows = read_csv_count("nlp_entities_clean.csv")
    relation_rows = read_csv_count("nlp_relations_clean.csv")
    type_counts = Counter(r["type"] for r in entity_rows)
    rel_counts = Counter(r["relation"] for r in relation_rows)

    doc = Document()
    section = doc.sections[0]
    section.page_width = Cm(21)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.15)
    section.bottom_margin = Cm(2.0)
    section.left_margin = Cm(2.45)
    section.right_margin = Cm(2.25)

    header = section.header.paragraphs[0]
    header.alignment = WD_ALIGN_PARAGRAPH.CENTER
    hr = header.add_run("自然语言处理课程知识图谱智能问答系统   系统说明书")
    set_run_font(hr, size=9.2, name="宋体")
    footer = section.footer.paragraphs[0]
    add_page_number(footer)

    styles = doc.styles
    styles["Normal"].font.name = "宋体"
    styles["Normal"]._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    styles["Normal"].font.size = Pt(10.5)

    # Cover
    for _ in range(4):
        doc.add_paragraph()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("自然语言处理课程知识图谱智能问答系统")
    set_run_font(r, size=24, bold=True, name="黑体")
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("-----系统说明书")
    set_run_font(r, size=18, bold=True, name="黑体")
    for _ in range(7):
        doc.add_paragraph()
    meta = doc.add_table(rows=5, cols=4)
    rows = [
        ("姓名", "学校", "学院", "专业班级"),
        ("陈佳梦", "湖南农业大学", "信息与智能科学技术学院", "智能科学与技术相关专业"),
        ("项目名称", "自然语言处理课程知识图谱构建与智能问答系统", "课程", "知识工程课程设计"),
        ("指导老师", "曹晓兰", "完成时间", "2026年5月"),
        ("运行环境", "Windows / Linux + Python + Neo4j", "远端主机", "ccjm / dlp14"),
    ]
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            set_cell_text(meta.rows[i].cells[j], val, bold=(i == 0 or j in [0, 2]), size=10.0)
            if i == 0 or j in [0, 2]:
                shade_cell(meta.rows[i].cells[j], "EAF2F8")
    style_table(meta)

    doc.add_page_break()

    # TOC
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("目录")
    set_run_font(r, size=16, bold=True, name="黑体")
    toc = [
        ("一、简介", "1"),
        ("1.1 编写目的及背景", "1"),
        ("1.2 参考资料", "1"),
        ("二、产品概述", "2"),
        ("2.1 总体框架", "2"),
        ("2.2 系统架构", "3"),
        ("2.3 软件运行环境", "4"),
        ("2.4 图谱数据字段", "4"),
        ("三、使用说明", "7"),
        ("3.1 环境准备与启动", "7"),
        ("3.2 图谱构建与数据验证", "8"),
        ("3.3 可视化浏览与智能问答", "9"),
        ("四、人员安排", "12"),
        ("五、创新性和实用性", "13"),
        ("六、总结", "15"),
    ]
    for title, page in toc:
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Cm(0.4 if "." in title else 0)
        p.paragraph_format.space_after = Pt(2)
        r = p.add_run(f"{title} " + "." * max(6, 58 - len(title) * 2) + f" {page}")
        set_run_font(r, size=10.5)
    doc.add_page_break()

    add_title(doc, "一、简介")
    add_body(doc, "本说明书用于介绍“自然语言处理课程知识图谱智能问答系统”的设计目的、功能组成、运行环境、数据结构和使用方式。系统围绕自然语言处理课程知识点构建结构化知识图谱，并提供可视化浏览、自然语言问答、局部子图联动等功能，便于课程设计评审、答辩演示和后续学习复用。")

    add_title(doc, "1.1 编写目的及背景", size=13)
    add_body(doc, "自然语言处理课程涉及概念、模型、任务、数据集、研究者、机构、论文和评测指标等多类知识对象，知识点之间存在演进、应用、包含、前置依赖和评测等复杂关系。传统线性笔记难以体现这种网状关联，学生在复习和检索时也难以快速定位上下文。")
    add_body(doc, "本项目选择“自然语言处理”作为知识工程课程设计对象，使用 Python、Neo4j、FastAPI 和 Web 前端构建课程知识图谱与智能问答系统。系统通过高质量知识库、数据生成器、关系扩展规则和清洗流程形成规范化实体与关系，再将结果导入 Neo4j 并通过前端页面展示。")

    add_title(doc, "1.2 参考资料", size=13)
    add_rows_table(
        doc,
        ["序号", "参考资料名称", "用途"],
        [
            (1, "《知识工程课程设计要求》", "确定课程选题、三元组数量、问答与可视化要求"),
            (2, "项目 README、SHOWCASE、运行清单", "整理系统功能、运行步骤和展示截图"),
            (3, "entity_design_summary.md", "整理实体类别、关系类型、属性字段和规模数据"),
            (4, "NLP课程知识图谱_卓越级落地实施方案.md", "提炼系统目标、评分点映射和实施策略"),
            (5, "Neo4j、FastAPI、Python 相关文档", "支撑图数据库导入、接口服务和工程运行"),
        ],
        widths=[1.2, 5.2, 8.5],
    )

    add_title(doc, "二、产品概述")
    add_title(doc, "2.1 总体框架", size=13)
    add_body(doc, "系统采用“数据层—图谱层—服务层—展示层”的分层结构。底层通过 CSV、课程语料和高质量知识库提供实体与关系数据；图谱层使用 Neo4j 存储节点、边与属性；服务层通过 FastAPI 封装问答接口；展示层提供全局图谱浏览、节点搜索、类型筛选和问答联动。")
    add_figure(doc, arch, "图 2.1.1 系统总体框架图")

    add_title(doc, "2.2 系统架构", size=13)
    add_body(doc, "系统建设流程从课程资料和术语库出发，先进行实体类别和关系类型设计，再通过数据生成器扩展关系并执行清洗校验，最终导入 Neo4j。问答端先进行实体识别和意图识别，再生成或选择 Cypher 查询模板；当图谱命中不足时，可通过大模型增强回答，形成“结构化检索 + 生成式补充”的混合问答链路。")
    add_figure(doc, flow, "图 2.2.1 知识图谱构建与问答处理流程图")

    add_title(doc, "2.3 软件运行环境", size=13)
    add_title(doc, "2.3.1 客户端", size=12, before=5)
    add_body(doc, "客户端推荐使用 Edge、Chrome 等现代浏览器访问 Web 页面。浏览器需要支持 JavaScript、Fetch API 和 Canvas/SVG 图形渲染，以保证图谱可视化、节点筛选和问答交互正常运行。")
    add_title(doc, "2.3.2 服务器端", size=12, before=5)
    add_body(doc, "服务器端推荐 Python 3.8 及以上版本，安装 requirements.txt 中的依赖。图数据库使用 Neo4j，后端服务使用 FastAPI 与 Uvicorn，问答增强可按需要配置 SiliconFlow、OpenAI-compatible、DeepSeek、Qwen、Ollama 等模型接口。远端演示环境可通过 ssh ccjm 连接至 dlp14 主机。")
    add_rows_table(
        doc,
        ["模块", "推荐配置", "说明"],
        [
            ("Python服务", "Python 3.8+ / FastAPI / Uvicorn", "提供数据处理、问答接口和服务调度"),
            ("图数据库", "Neo4j Community 4.x+", "存储知识节点、关系和属性，支持 Cypher 查询"),
            ("前端页面", "HTML5 / CSS3 / JavaScript", "提供图谱浏览、搜索筛选和问答交互"),
            ("运行脚本", "main.py / qa_system.py / 启动脚本", "支持一键构建、分步调试和演示运行"),
        ],
        widths=[3.0, 5.0, 7.0],
    )

    add_title(doc, "2.4 图谱数据字段", size=13)
    add_body(doc, f"当前清洗后的主数据包含 {len(entity_rows)} 个实体节点和 {len(relation_rows)} 条关系，实体类型覆盖 Concept、Model、Task、Dataset、Organization、Researcher、Framework、Metric、Publication 等类别，关系类型共 {len(rel_counts)} 种。")
    add_rows_table(
        doc,
        ["字段", "字段含义", "示例"],
        [
            ("name", "实体唯一名称", "Transformer、BERT、自然语言处理"),
            ("type", "实体类别", "Model、Concept、Task"),
            ("description", "实体说明", "完全基于 Self-Attention 的模型架构"),
            ("formula", "数学公式或核心表达，可为空", "Attention(Q,K,V)=softmax(...)V"),
            ("aliases", "中英文别名", "NLP、Bidirectional Encoder Representations"),
            ("characteristics", "实体特征", "支持并行训练、适合预训练"),
        ],
        widths=[3.0, 6.2, 5.8],
    )
    add_caption(doc, "表 2.4.1 实体节点字段说明")
    top_types = [(k, v) for k, v in type_counts.most_common()]
    add_rows_table(doc, ["实体类型", "数量", "说明"], [(k, v, {
        "Concept": "核心概念",
        "Model": "模型与算法架构",
        "Task": "下游任务",
        "Dataset": "数据集与基准",
        "Organization": "机构组织",
        "Researcher": "研究者",
        "Framework": "工具框架",
        "Metric": "评测指标",
        "Publication": "论文成果",
    }.get(k, "知识对象")) for k, v in top_types], widths=[3.5, 2.0, 9.5])
    add_caption(doc, "表 2.4.2 实体类型统计")
    add_rows_table(
        doc,
        ["关系类型", "数量", "含义"],
        [(k, v, {
            "RELATED_TO": "一般相关关系",
            "APPLIED_TO": "应用于某任务",
            "SUPPORTS": "框架或工具支持",
            "IS_SUBCLASS_OF": "属于某一类别",
            "EVOLVED_FROM": "演进自",
            "DEVELOPED_BY": "由某机构开发",
            "CONTAINS": "包含组成部分",
            "USES": "使用某技术",
            "EVALUATED_BY": "由指标或基准评测",
            "PREREQUISITE_OF": "前置依赖",
            "BENCHMARKS": "数据集测评任务",
            "WORKS_FOR": "研究者任职关系",
            "TRAINED_ON": "训练数据集",
            "PUBLISHED_BY": "论文或成果发布方",
            "IS_PART_OF": "隶属于上位概念",
            "INVENTED_BY": "由研究者发明",
        }.get(k, "关系")) for k, v in rel_counts.most_common()],
        widths=[4.3, 1.8, 8.8],
    )
    add_caption(doc, "表 2.4.3 关系类型统计")

    add_title(doc, "三、使用说明")
    add_body(doc, "系统用户主要包括课程设计评审人员、项目演示人员和学习者。为避免重复说明，本章以演示用户视角介绍从环境准备、图谱构建到问答使用的完整流程。")

    add_title(doc, "3.1 环境准备与启动", size=13)
    add_body(doc, "使用前需要确认 Python、Neo4j 和浏览器环境正常。若在远端环境运行，可通过 ssh ccjm 连接服务器，进入知识工程课程设计目录后执行相关命令。")
    add_rows_table(
        doc,
        ["步骤", "命令或操作", "说明"],
        [
            ("1", "pip install -r requirements.txt", "安装 Python 依赖"),
            ("2", "python init_dirs.py", "初始化 data、corpus、web 等目录"),
            ("3", "python main.py", "执行主流程，生成数据并构建图谱"),
            ("4", "python qa_system.py", "启动智能问答服务"),
            ("5", "打开 index.html 或访问 API 文档", "进行图谱浏览和问答测试"),
        ],
        widths=[1.4, 5.8, 7.8],
    )

    add_title(doc, "3.2 图谱构建与数据验证", size=13)
    add_body(doc, "图谱构建完成后，可在 Neo4j Browser 中使用 Cypher 查看节点与关系数量，也可以检查 data 目录下的实体、关系和清洗结果文件。项目要求不少于 300 条三元组，本系统清洗后的关系数量已达到 1678 条，明显超过基础要求。")
    add_rows_table(
        doc,
        ["验证项", "推荐查询或文件", "预期结果"],
        [
            ("节点数量", "MATCH (n) RETURN count(n)", "不少于 200 个节点"),
            ("关系数量", "MATCH ()-[r]->() RETURN count(r)", "不少于 1000 条关系"),
            ("关系结构", "MATCH (n)-[r]->(m) RETURN n,r,m LIMIT 100", "可浏览局部图谱"),
            ("清洗文件", "data/nlp_entities_clean.csv", "实体字段完整、类别规范"),
            ("关系文件", "data/nlp_relations_clean.csv", "关系端点存在、类型统一"),
        ],
        widths=[3.2, 6.0, 5.8],
    )

    add_title(doc, "3.3 可视化浏览与智能问答", size=13)
    add_body(doc, "系统首页左侧提供问答输入区，右侧展示知识图谱网络。用户可以通过搜索框定位实体，通过类型筛选查看不同类别节点，也可以通过自然语言提问触发局部子图聚焦。")
    add_figure(doc, overview, "图 3.3.1 全局知识图谱浏览界面")
    add_body(doc, "在全局视图中，不同颜色代表不同实体类型。用户可以通过节点搜索、类型筛选、图谱缩放和拖拽查看 NLP 领域中的概念、模型、任务、数据集、论文、研究者与机构之间的连接。")
    add_figure(doc, qa, "图 3.3.2 Transformer 问答与局部子图联动界面")
    add_body(doc, "当用户输入“什么是 Transformer”时，系统会识别问题中的核心实体，查询图谱中的相关关系，并在回答区返回自然语言解释。同时右侧图谱会聚焦 Transformer 相关的一跳子图，便于继续探索 BERT、GPT、Attention 等相关知识。")

    add_title(doc, "3.4 常用问答示例", size=13)
    add_rows_table(
        doc,
        ["序号", "示例问题", "预期功能"],
        [
            (1, "什么是 Transformer？", "概念解释 + 相关子图"),
            (2, "BERT 应用于什么任务？", "关系查询 APPLIED_TO"),
            (3, "GPT 是谁开发的？", "机构查询 DEVELOPED_BY"),
            (4, "BERT 基于什么模型？", "模型演进 EVOLVED_FROM"),
            (5, "Attention 机制是什么？", "知识解释 + 相关节点推荐"),
        ],
        widths=[1.2, 6.0, 7.8],
    )

    add_title(doc, "四、人员安排")
    add_title(doc, "4.1 人员分工", size=13)
    add_rows_table(
        doc,
        ["人员", "任务描述"],
        [
            ("陈佳梦", "完成项目选题、课程知识体系整理、本体结构设计与图谱数据组织。"),
            ("陈佳梦", "编写 crawler.py、ner_extractor.py、data_generator.py、kg_builder.py、main.py 等核心流程模块。"),
            ("陈佳梦", "实现 FastAPI 问答服务、前端图谱展示页面、问答联动效果和运行检查文档。"),
            ("陈佳梦", "整理 README、运行清单、答辩材料和系统说明文档，并完成远端环境演示准备。"),
        ],
        widths=[3.0, 12.0],
    )
    add_title(doc, "4.2 详细内容安排", size=13)
    for item in [
        "知识体系设计阶段：根据课程要求确定 NLP 课程知识图谱主题，梳理实体类别、关系类型和属性字段，形成可落库的图谱模式。",
        "数据构建阶段：结合高质量知识库、课程语料和可选爬虫数据生成实体与关系，使用清洗策略解决噪声实体、关系端点缺失和关系类型不统一问题。",
        "图谱构建阶段：通过 Neo4j 约束、批量导入和 Cypher 查询完成知识图谱存储，保证节点与关系可检索、可统计、可展示。",
        "问答系统阶段：设计实体识别、意图识别、Cypher 模板、图谱命中判断和 LLM 增强回答流程，实现知识问答和局部子图联动。",
        "文档与演示阶段：整理运行清单、效果截图、项目说明和答辩材料，保证系统能够按步骤复现与展示。",
    ]:
        add_body(doc, item)

    add_title(doc, "五、创新性和实用性")
    add_title(doc, "5.1 实用性", size=13)
    for item in [
        "面向课程复习：系统将自然语言处理知识从线性文本整理为图谱结构，适合复习概念、模型演进和任务关联。",
        "检索效率高：用户可直接通过节点搜索、类型筛选和自然语言问答定位知识点，减少人工翻阅资料的时间。",
        "展示效果直观：全局图谱与局部子图联动，能够清晰展示知识点之间的上下游关系和相邻知识网络。",
        "工程可运行：项目包含运行脚本、依赖文件、数据文件、日志和检查清单，可在本地或远端环境复现。",
    ]:
        add_body(doc, item)
    add_title(doc, "5.2 创新性", size=13)
    for item in [
        "课程知识图谱与 KBQA 结合：不是仅展示静态图谱，而是提供自然语言问答入口，将图谱查询结果转化为可读答案。",
        "数据质量治理机制：针对原始抽取中出现的长文本误识别、关系类型混乱和孤立节点问题，引入高质量知识库与关系扩展规则。",
        "混合问答链路：优先使用图谱检索保证答案可解释性，在命中不足时再调用大模型增强，兼顾可靠性与表达能力。",
        "可视化联动：用户提问后能够同步查看相关节点和关系，不仅得到答案，也能继续追踪知识脉络。",
    ]:
        add_body(doc, item)

    add_title(doc, "六、总结")
    add_body(doc, "自然语言处理课程知识图谱智能问答系统完成了从课程知识整理、实体关系设计、数据清洗、Neo4j 图谱构建，到 FastAPI 问答服务和 Web 可视化展示的完整闭环。系统当前清洗数据包含 246 个实体和 1678 条关系，覆盖 9 类主要实体和 16 类关系类型，满足并超过课程设计关于三元组数量、知识体系设计、查询功能和问答功能的要求。")
    add_body(doc, "后续可继续从三个方向优化：一是引入更强的实体链接和关系抽取模型，提高非结构化文本自动抽取质量；二是补充问答评测集，统计图谱命中率、召回率和响应延迟；三是将服务、Neo4j 和前端用 Docker Compose 统一部署，使系统更便于迁移和展示。")

    # Final formatting pass
    for p in doc.paragraphs:
        if p.style.name == "Normal":
            p.paragraph_format.line_spacing = 1.25

    doc.save(DOCX_PATH)
    return DOCX_PATH


if __name__ == "__main__":
    print(build_doc())
