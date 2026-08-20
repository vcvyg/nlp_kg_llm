from __future__ import annotations

from pathlib import Path
import csv
from collections import Counter

from PIL import Image, ImageDraw
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

from build_system_manual import (
    ASSET_DIR,
    BASE,
    FIG_H_CM,
    FIG_W_CM,
    IMG_H,
    IMG_W,
    add_caption,
    add_figure,
    add_page_number,
    add_rows_table,
    add_title,
    arrow,
    cn_font,
    draw_centered_text,
    make_architecture_diagram,
    make_workflow_diagram,
    normalize_existing_image,
    rounded_box,
    set_cell_text,
    set_run_font,
    shade_cell,
    style_table,
)


OUT_DIR = BASE / "output" / "documents"
OUT_DIR.mkdir(parents=True, exist_ok=True)
DOCX_PATH = OUT_DIR / "NLP知识图谱智能问答系统说明书_详细版.docx"


def read_csv_rows(name: str):
    p = BASE / "data" / name
    with p.open("r", encoding="utf-8-sig", errors="replace", newline="") as f:
        return list(csv.DictReader(f))


def add_body(doc: Document, text: str, first_indent: bool = True, size: float = 10.5):
    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = Cm(0.74) if first_indent else None
    p.paragraph_format.line_spacing = 1.25
    p.paragraph_format.space_after = Pt(4)
    r = p.add_run(text)
    set_run_font(r, size=size)
    return p


def add_list(doc: Document, items: list[str]):
    for item in items:
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Cm(0.45)
        p.paragraph_format.first_line_indent = Cm(-0.25)
        p.paragraph_format.line_spacing = 1.2
        p.paragraph_format.space_after = Pt(3)
        r = p.add_run(f"- {item}")
        set_run_font(r, size=10.2)


def set_doc_defaults(doc: Document):
    section = doc.sections[0]
    section.page_width = Cm(21)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.05)
    section.bottom_margin = Cm(1.95)
    section.left_margin = Cm(2.35)
    section.right_margin = Cm(2.2)

    header = section.header.paragraphs[0]
    header.alignment = WD_ALIGN_PARAGRAPH.CENTER
    hr = header.add_run("自然语言处理课程知识图谱智能问答系统   系统说明书")
    set_run_font(hr, size=9.2)
    footer = section.footer.paragraphs[0]
    add_page_number(footer)

    styles = doc.styles
    styles["Normal"].font.name = "宋体"
    styles["Normal"]._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    styles["Normal"].font.size = Pt(10.5)


def draw_numbered_marker(draw: ImageDraw.ImageDraw, xy, num: int, fill="#ef4444"):
    x, y = xy
    draw.ellipse((x - 18, y - 18, x + 18, y + 18), fill=fill, outline="#ffffff", width=3)
    f = cn_font(22, True)
    txt = str(num)
    b = draw.textbbox((0, 0), txt, font=f)
    draw.text((x - (b[2] - b[0]) / 2, y - (b[3] - b[1]) / 2 - 1), txt, font=f, fill="#ffffff")


def callout_image(src: Path, dst: Path, title: str, markers: list[tuple[int, int, str]]):
    base = Image.open(src).convert("RGB")
    if base.size != (IMG_W, IMG_H):
        base = base.resize((IMG_W, IMG_H), Image.LANCZOS)
    overlay = Image.new("RGBA", base.size, (255, 255, 255, 0))
    d = ImageDraw.Draw(overlay)
    title_font = cn_font(42, True)
    label_font = cn_font(22, True)
    small_font = cn_font(19)
    d.rounded_rectangle((35, 26, 775, 96), radius=22, fill=(255, 255, 255, 235), outline=(79, 70, 229, 255), width=3)
    d.text((62, 43), title, font=title_font, fill=(37, 44, 69, 255))
    for idx, (x, y, label) in enumerate(markers, 1):
        draw_numbered_marker(d, (x, y), idx)
        tx = min(max(x + 24, 40), IMG_W - 420)
        ty = min(max(y - 22, 110), IMG_H - 55)
        d.rounded_rectangle((tx, ty, tx + 385, ty + 44), radius=14, fill=(255, 255, 255, 230), outline=(239, 68, 68, 255), width=2)
        d.text((tx + 14, ty + 10), f"{idx}. {label}", font=small_font if len(label) > 18 else label_font, fill=(31, 41, 55, 255))
        d.line((x + 17, y, tx, ty + 22), fill=(239, 68, 68, 210), width=3)
    out = Image.alpha_composite(base.convert("RGBA"), overlay).convert("RGB")
    out.save(dst)


def mock_search_image(dst: Path):
    img = Image.new("RGB", (IMG_W, IMG_H), "#f5f7fb")
    d = ImageDraw.Draw(img)
    title = cn_font(46, True)
    h = cn_font(28, True)
    body = cn_font(23)
    small = cn_font(20)
    d.text((70, 50), "节点搜索与结果选择界面", font=title, fill="#1f3a5f")
    rounded_box(d, (95, 155, 1345, 785), "#ffffff", outline="#d0d7e2", radius=30)
    d.text((150, 215), "搜索节点...", font=body, fill="#94a3b8")
    rounded_box(d, (130, 190, 720, 260), "#ffffff", outline="#cbd5e1", radius=18, width=3)
    d.text((760, 207), "输入关键词后 200ms 防抖查询 /api/search", font=body, fill="#334155")
    results = [
        ("Transformer", "Model", "#91cc75"),
        ("BERT", "Model", "#91cc75"),
        ("Attention", "Concept", "#5470c6"),
        ("Text classification", "Task", "#fac858"),
    ]
    y = 292
    for i, (name, typ, color) in enumerate(results, 1):
        rounded_box(d, (130, y, 720, y + 78), "#f8fafc", outline="#e2e8f0", radius=16, width=2)
        d.ellipse((158, y + 27, 182, y + 51), fill=color)
        d.text((205, y + 24), name, font=h, fill="#1f2937")
        d.rounded_rectangle((560, y + 20, 690, y + 58), radius=18, fill="#edf2ff")
        d.text((585, y + 29), typ, font=small, fill="#475569")
        y += 91
    callouts = [
        (420, 225, "搜索输入框"),
        (420, 333, "结果名称"),
        (622, 333, "实体类型标签"),
        (173, 333, "类型颜色点"),
        (420, 606, "点击结果聚焦子图"),
    ]
    for idx, (x, y, label) in enumerate(callouts, 1):
        draw_numbered_marker(d, (x, y), idx)
        d.text((790, 300 + idx * 58), f"{idx}. {label}", font=body, fill="#334155")
    img.save(dst)


def mock_node_detail_image(dst: Path):
    img = Image.new("RGB", (IMG_W, IMG_H), "#f7f8fc")
    d = ImageDraw.Draw(img)
    title = cn_font(46, True)
    h = cn_font(30, True)
    body = cn_font(23)
    small = cn_font(20)
    d.text((70, 50), "节点详情浮层与节点操作", font=title, fill="#1f3a5f")
    rounded_box(d, (80, 135, 1360, 810), "#ffffff", outline="#d0d7e2", radius=32)
    rounded_box(d, (215, 185, 640, 690), "#ffffff", outline="#94a3b8", radius=24, width=3)
    d.text((590, 205), "×", font=cn_font(32, True), fill="#475569")
    d.rounded_rectangle((250, 235, 380, 274), radius=18, fill="#91cc75")
    d.text((278, 244), "Model", font=small, fill="#ffffff")
    d.text((250, 305), "Transformer", font=cn_font(36, True), fill="#111827")
    desc = "基于 Self-Attention 的序列建模架构，常用于机器翻译、文本生成、问答和预训练语言模型。"
    draw_centered_text(d, (250, 375, 600, 500), desc, body, "#374151", max_width=330)
    rounded_box(d, (250, 555, 430, 620), "#4f46e5", outline="#4f46e5", radius=24)
    d.text((285, 574), "展开关系网", font=small, fill="#ffffff")
    rounded_box(d, (452, 555, 600, 620), "#f8fafc", outline="#cbd5e1", radius=24)
    d.text((495, 574), "问答", font=small, fill="#334155")
    for idx, (x, y, label) in enumerate([
        (603, 221, "关闭浮层"),
        (314, 254, "实体类型"),
        (405, 323, "节点名称"),
        (425, 428, "节点描述"),
        (340, 588, "展开关系网"),
        (525, 588, "问答"),
    ], 1):
        draw_numbered_marker(d, (x, y), idx)
        d.text((765, 205 + idx * 70), f"{idx}. {label}", font=body, fill="#334155")
    img.save(dst)


def mock_api_image(dst: Path):
    img = Image.new("RGB", (IMG_W, IMG_H), "#f8fafc")
    d = ImageDraw.Draw(img)
    title = cn_font(46, True)
    h = cn_font(27, True)
    body = cn_font(21)
    d.text((70, 48), "后端接口与前端功能对应关系", font=title, fill="#123c69")
    left = [
        ("页面初始化", "/api/stats, /api/types, /api/graph"),
        ("节点搜索", "/api/search?q=..."),
        ("展开子图", "/api/graph/entity/{name}?depth=1..3"),
        ("智能问答", "POST /api/ask"),
        ("规则问答", "POST /api/ask/rule"),
        ("LLM问答", "POST /api/ask/smart"),
        ("健康检查", "/api/health"),
    ]
    y = 150
    for i, (name, api) in enumerate(left, 1):
        color = "#e7f0ff" if i % 2 else "#eaf8f0"
        rounded_box(d, (120, y, 620, y + 68), color, outline="#2563eb", radius=18, width=2)
        d.text((150, y + 19), name, font=h, fill="#1e3a8a")
        rounded_box(d, (720, y, 1300, y + 68), "#ffffff", outline="#cbd5e1", radius=18, width=2)
        d.text((750, y + 21), api, font=body, fill="#334155")
        arrow(d, (625, y + 34), (710, y + 34), color="#2563eb", width=4)
        y += 88
    img.save(dst)


def mock_data_pipeline_image(dst: Path):
    img = Image.new("RGB", (IMG_W, IMG_H), "#f8fbf9")
    d = ImageDraw.Draw(img)
    title = cn_font(46, True)
    h = cn_font(27, True)
    body = cn_font(21)
    d.text((70, 48), "数据构建、清洗与图谱入库功能", font=title, fill="#16523d")
    boxes = [
        ("init_dirs.py", "创建目录"),
        ("crawler.py", "可选爬虫"),
        ("ner_extractor.py", "NER/RE抽取"),
        ("nlp_knowledge_base.py", "高质量知识库"),
        ("data_generator.py", "实体关系扩展"),
        ("data_cleaner.py", "清洗校验"),
        ("kg_builder.py", "Neo4j入库"),
        ("qa_system.py", "问答服务"),
    ]
    coords = [(80, 190), (390, 190), (700, 190), (1010, 190), (80, 470), (390, 470), (700, 470), (1010, 470)]
    for idx, ((name, desc), (x, y)) in enumerate(zip(boxes, coords), 1):
        rounded_box(d, (x, y, x + 250, y + 125), "#ffffff", outline="#24815f", radius=22, width=3)
        d.text((x + 25, y + 26), name, font=h if len(name) < 16 else body, fill="#174c3c")
        d.text((x + 55, y + 78), desc, font=body, fill="#475569")
        if idx not in [4, 8]:
            arrow(d, (x + 260, y + 62), (x + 300, y + 62), color="#24815f", width=4)
    arrow(d, (1135, 325), (205, 455), color="#24815f", width=4)
    arrow(d, (1135, 595), (1135, 685), color="#24815f", width=4)
    d.text((180, 735), "输出结果：nlp_entities_clean.csv、nlp_relations_clean.csv、Neo4j节点关系、Web问答与图谱展示。", font=body, fill="#334155")
    img.save(dst)


def prepare_assets():
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    arch = ASSET_DIR / "detail-architecture.png"
    flow = ASSET_DIR / "detail-workflow.png"
    overview = ASSET_DIR / "detail-kg-overview.png"
    qa = ASSET_DIR / "detail-qa-subgraph.png"
    make_architecture_diagram(arch)
    make_workflow_diagram(flow)
    normalize_existing_image(BASE / "docs" / "assets" / "knowledge-graph-overview.png", overview)
    normalize_existing_image(BASE / "docs" / "assets" / "qa-transformer-subgraph.png", qa)

    callout_image(
        overview,
        ASSET_DIR / "detail-ui-overview-callouts.png",
        "首页整体功能分区",
        [
            (65, 36, "品牌区"),
            (910, 36, "节点统计"),
            (1034, 36, "关系统计"),
            (1180, 36, "大模型状态"),
            (1298, 36, "Neo4j入口"),
            (315, 125, "智能问答区"),
            (970, 125, "图谱可视化区"),
            (545, 866, "发送按钮"),
            (880, 176, "图谱工具栏"),
            (760, 806, "节点类型图例"),
        ],
    )
    callout_image(
        qa,
        ASSET_DIR / "detail-qa-callouts.png",
        "问答联动界面功能点",
        [
            (550, 314, "用户问题气泡"),
            (280, 420, "系统回答"),
            (347, 519, "相关节点标签"),
            (470, 820, "示例问题"),
            (550, 865, "发送按钮"),
            (1000, 153, "子图面包屑"),
            (903, 205, "深度选择"),
            (957, 204, "刷新"),
            (1010, 204, "全景"),
            (1063, 204, "导出"),
        ],
    )
    mock_search_image(ASSET_DIR / "detail-search.png")
    mock_node_detail_image(ASSET_DIR / "detail-node-detail.png")
    mock_api_image(ASSET_DIR / "detail-api.png")
    mock_data_pipeline_image(ASSET_DIR / "detail-data-pipeline.png")
    return {
        "arch": arch,
        "flow": flow,
        "overview": overview,
        "qa": qa,
        "overview_callouts": ASSET_DIR / "detail-ui-overview-callouts.png",
        "qa_callouts": ASSET_DIR / "detail-qa-callouts.png",
        "search": ASSET_DIR / "detail-search.png",
        "node_detail": ASSET_DIR / "detail-node-detail.png",
        "api": ASSET_DIR / "detail-api.png",
        "data_pipeline": ASSET_DIR / "detail-data-pipeline.png",
    }


def add_cover(doc: Document):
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
    meta = doc.add_table(rows=6, cols=4)
    data = [
        ("姓名", "学校", "学院", "专业班级"),
        ("陈佳梦", "湖南农业大学", "信息与智能科学技术学院", "智能科学与技术相关专业"),
        ("项目名称", "自然语言处理课程知识图谱构建与智能问答系统", "课程", "知识工程课程设计"),
        ("项目类型", "NLP课程知识图谱 + KBQA问答系统", "系统版本", "课程设计演示版"),
        ("指导老师", "曹晓兰", "完成时间", "2026年5月"),
        ("运行环境", "Windows / Linux + Python + Neo4j", "远端主机", "ccjm / dlp14"),
    ]
    for i, row in enumerate(data):
        for j, val in enumerate(row):
            set_cell_text(meta.rows[i].cells[j], val, bold=(i == 0 or j in [0, 2]), size=10.0)
            if i == 0 or j in [0, 2]:
                shade_cell(meta.rows[i].cells[j], "EAF2F8")
    style_table(meta)
    doc.add_page_break()


def add_toc(doc: Document):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("目录")
    set_run_font(r, size=16, bold=True, name="黑体")
    toc = [
        "一、简介",
        "1.1 编写目的及背景",
        "1.2 参考资料",
        "二、产品概述",
        "2.1 总体框架",
        "2.2 系统架构",
        "2.3 软件运行环境",
        "2.4 图谱数据字段",
        "2.5 功能清单",
        "三、使用说明",
        "3.1 连接远端与启动系统",
        "3.2 首页整体功能区",
        "3.3 顶部状态栏和Neo4j入口",
        "3.4 智能问答面板",
        "3.5 示例问题按钮",
        "3.6 输入框、发送按钮和等待状态",
        "3.7 回答结果、相关节点和会话记忆",
        "3.8 图谱面板和面包屑导航",
        "3.9 节点搜索和结果选择",
        "3.10 深度选择、刷新、全景和导出",
        "3.11 图谱画布交互",
        "3.12 节点详情浮层",
        "3.13 节点类型图例筛选",
        "3.14 空状态、异常状态和响应式布局",
        "3.15 后端API功能",
        "3.16 数据构建功能",
        "四、人员安排",
        "五、创新性和实用性",
        "六、总结",
    ]
    for i, title in enumerate(toc, 1):
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Cm(0.4 if "." in title else 0)
        p.paragraph_format.space_after = Pt(1)
        r = p.add_run(f"{title} " + "." * max(6, 58 - len(title) * 2) + " ")
        set_run_font(r, size=10.0)
    doc.add_page_break()


def build_doc():
    assets = prepare_assets()
    entity_rows = read_csv_rows("nlp_entities_clean.csv")
    relation_rows = read_csv_rows("nlp_relations_clean.csv")
    type_counts = Counter(r["type"] for r in entity_rows)
    rel_counts = Counter(r["relation"] for r in relation_rows)

    doc = Document()
    set_doc_defaults(doc)
    add_cover(doc)
    add_toc(doc)

    add_title(doc, "一、简介")
    add_body(doc, "本说明书面向“自然语言处理课程知识图谱智能问答系统”的使用者、评审老师和后续维护人员编写，详细介绍系统背景、总体架构、运行环境、数据结构、前端每个按钮和后端每个核心功能的使用方式。文档结构参考署名版系统说明书模板，采用封面、目录、简介、产品概述、使用说明、人员安排、创新性和总结的形式。")
    add_body(doc, "与简要项目报告不同，本说明书重点强调“怎样使用”和“每个功能对应什么操作”。用户只需要按照本文档的步骤启动 Neo4j 与 FastAPI 服务，即可完成图谱浏览、节点搜索、实体子图查看、问答交互、结果导出和接口测试。")

    add_title(doc, "1.1 编写目的及背景", size=13)
    add_body(doc, "自然语言处理课程知识点具有数量多、更新快、关系复杂的特点。以 Transformer、BERT、GPT、Attention、NER、机器翻译等知识为例，它们之间既有模型演进关系，又有任务应用关系，还有论文、机构、研究者和数据集之间的交叉关系。若只用线性笔记整理，难以体现知识网络。")
    add_body(doc, "本系统将自然语言处理课程内容转化为知识图谱，并在图谱基础上提供问答系统。系统不仅能回答“什么是 Transformer”这类定义问题，也能回答“BERT 应用于什么任务”“GPT 是谁开发的”“Transformer 和 Attention 有什么关系”等结构化关系问题。")
    add_body(doc, "项目同时对课程设计评分点进行覆盖：三元组数量远超 300 条；实体类型覆盖概念、模型、任务、数据集、机构、研究者、框架、论文、指标等；支持 Neo4j 存储和 Cypher 查询；实现 Web 可视化和 KBQA 智能问答；并保留非结构化文本抽取、爬虫、清洗和 LLM 增强模块。")

    add_title(doc, "1.2 参考资料", size=13)
    add_rows_table(
        doc,
        ["序号", "参考资料名称", "用途"],
        [
            (1, "T244312Gd系统说明文档（署名版）.pdf", "作为格式、章节顺序、图表编号和使用说明写法参考"),
            (2, "课程设计要求.md", "确定知识工程课程设计的选题、数据量、功能和评分标准"),
            (3, "README.md / SHOWCASE.md / 运行清单.md", "整理运行步骤、演示功能和截图说明"),
            (4, "entity_design_summary.md", "整理实体类别、关系类型、属性字段和数据规模"),
            (5, "index.html / qa_system.py", "提取前端按钮、图谱交互和后端 API 细节"),
            (6, "data/*.csv", "统计实体数量、关系数量、关系类型和字段结构"),
        ],
        widths=[1.1, 6.0, 8.0],
    )

    add_title(doc, "二、产品概述")
    add_title(doc, "2.1 总体框架", size=13)
    add_body(doc, "系统总体由数据构建层、图谱存储层、问答服务层和前端展示层组成。数据构建层负责整理 NLP 课程知识、清洗实体关系并输出 CSV；图谱存储层使用 Neo4j 保存节点、关系与属性；问答服务层通过 FastAPI 提供 REST 接口；前端展示层使用 Vue 和 ECharts 提供图谱可视化与问答联动。")
    add_figure(doc, assets["arch"], "图 2.1.1 系统总体框架图")

    add_title(doc, "2.2 系统架构", size=13)
    add_body(doc, "系统架构的核心流程是：先准备课程资料、术语库和高质量知识库；再完成实体类别和关系类型设计；然后由数据生成器输出实体表和关系表；经过端点校验、关系类型规范化和孤立节点处理后导入 Neo4j；最后由问答服务和可视化页面向用户提供使用入口。")
    add_figure(doc, assets["flow"], "图 2.2.1 知识图谱构建与问答处理流程图")

    add_title(doc, "2.3 软件运行环境", size=13)
    add_rows_table(
        doc,
        ["环境项", "推荐配置", "说明"],
        [
            ("客户端浏览器", "Edge / Chrome", "支持 JavaScript、Fetch API、SVG/Canvas 渲染"),
            ("Python 后端", "Python 3.8+、FastAPI、Uvicorn", "提供问答、图谱查询、搜索和统计接口"),
            ("图数据库", "Neo4j Community 4.x+", "存储节点、关系和属性，支持 Cypher 查询"),
            ("前端资源", "index.html、Vue 3、ECharts 5、MathJax", "提供聊天、图谱、公式渲染和交互界面"),
            ("远端环境", "ssh ccjm，主机 dlp14，用户 taohy", "可进入远端知识工程课程设计目录运行演示"),
        ],
        widths=[3.1, 5.3, 6.7],
    )
    add_body(doc, "本地运行时，如直接双击 index.html，前端会自动使用 http://127.0.0.1:8000 作为后端接口地址；若由 FastAPI 静态服务返回页面，则接口路径使用同源地址。")

    add_title(doc, "2.4 图谱数据字段", size=13)
    add_body(doc, f"当前清洗后的主数据包含 {len(entity_rows)} 个实体节点、{len(relation_rows)} 条关系、{len(type_counts)} 类实体和 {len(rel_counts)} 类关系。实体与关系字段保持简洁，便于 CSV 导入 Neo4j，也便于前端显示节点名称、类型、描述和关系边。")
    add_rows_table(
        doc,
        ["实体字段", "字段含义", "前端/后端用途"],
        [
            ("name", "实体唯一名称", "节点显示、搜索匹配、问答实体识别"),
            ("type", "实体类别", "图例分类、节点颜色、类型筛选"),
            ("description", "实体说明", "节点详情浮层和定义类回答"),
            ("formula", "数学公式", "公式展示和 MathJax 渲染"),
            ("aliases", "别名/缩写", "实体识别和搜索补充"),
            ("characteristics", "核心特征", "扩展回答和节点说明"),
        ],
        widths=[3.2, 4.7, 7.2],
    )
    add_rows_table(
        doc,
        ["关系字段", "字段含义", "示例"],
        [
            ("source", "起点实体名称", "BERT"),
            ("relation", "关系类型", "EVOLVED_FROM / APPLIED_TO"),
            ("target", "终点实体名称", "Transformer / 命名实体识别"),
        ],
        widths=[3.2, 4.7, 7.2],
    )

    add_title(doc, "2.5 功能清单", size=13)
    add_rows_table(
        doc,
        ["功能模块", "包含功能", "对应文件或接口"],
        [
            ("数据生成", "实体与关系生成、关系扩展、CSV输出", "data_generator.py"),
            ("数据清洗", "噪声实体过滤、关系端点校验、关系类型统一", "data_cleaner.py / cleaning_report.json"),
            ("图谱入库", "Neo4j 约束创建、节点导入、关系导入、统计输出", "kg_builder.py"),
            ("主流程调度", "目录初始化、爬虫、数据生成、图谱构建、补全提示", "main.py"),
            ("智能问答", "实体识别、意图识别、Cypher 查询、LLM 增强", "qa_system.py / llm_service.py"),
            ("前端展示", "聊天、图谱、搜索、导出、图例筛选、节点详情", "index.html"),
            ("远端演示", "通过 ssh ccjm 登录 dlp14 主机运行", "ccjm / 知识工程课程设计目录"),
        ],
        widths=[3.0, 7.0, 5.1],
    )

    add_title(doc, "三、使用说明")
    add_body(doc, "本章按照实际使用顺序说明系统所有可见按钮、输入框、状态标签、图谱交互和后端接口。若用户只进行演示，可重点阅读 3.1 至 3.14；若需要调试接口和数据构建流程，可继续阅读 3.15 和 3.16。")

    add_title(doc, "3.1 连接远端与启动系统", size=13)
    add_body(doc, "远端环境已通过 ssh ccjm 验证，连接后用户目录为 /home_data/taohy，主机名为 dlp14，远端存在“知识工程课程设计”目录。若需要在远端演示，可按照下表操作。")
    add_rows_table(
        doc,
        ["步骤", "命令或操作", "功能说明"],
        [
            ("1", "ssh ccjm", "连接远端服务器。成功后进入 taohy 用户目录。"),
            ("2", "cd 知识工程课程设计", "进入项目目录，查看 main.py、qa_system.py、data 等文件。"),
            ("3", "python init_dirs.py", "初始化 data、corpus、web 等目录。已有目录时不会影响数据。"),
            ("4", "python main.py", "运行主流程，生成数据并导入 Neo4j。"),
            ("5", "python qa_system.py", "启动问答后端，默认监听 0.0.0.0:8000。"),
            ("6", "打开 index.html 或访问服务页面", "进入 Web 界面进行问答、图谱查看和导出。"),
        ],
        widths=[1.2, 5.6, 8.3],
    )
    add_body(doc, "若本地运行，需先确认 Neo4j 已启动且 config.py 中的 NEO4J_URI、NEO4J_USER、NEO4J_PASSWORD 配置正确。若前端提示服务器连接失败，通常是 qa_system.py 没有启动或端口不一致。")

    add_title(doc, "3.2 首页整体功能区", size=13)
    add_figure(doc, assets["overview_callouts"], "图 3.2.1 首页整体功能分区标注图")
    add_rows_table(
        doc,
        ["编号", "区域名称", "功能说明"],
        [
            (1, "品牌区", "显示系统名称和定位，用于说明该系统面向 NLP 知识图谱与大模型增强问答。"),
            (2, "节点统计", "显示当前图数据库中的节点数量，由 /api/stats 返回。"),
            (3, "关系统计", "显示当前图数据库中的关系数量，由 /api/stats 返回。"),
            (4, "大模型状态", "当后端检测到 LLM 服务可用时显示，用于提示问答可启用增强模式。"),
            (5, "Neo4j入口", "点击后打开 Neo4j Browser，便于查看原始图数据库。"),
            (6, "智能问答区", "用户输入问题、点击示例、查看系统回答与相关节点。"),
            (7, "图谱可视化区", "显示全局图谱或某个实体的局部关系网。"),
            (8, "发送按钮", "提交输入框中的自然语言问题。"),
            (9, "图谱工具栏", "包含搜索、深度、刷新、全景和导出。"),
            (10, "节点类型图例", "点击类型可显示或隐藏对应类别节点。"),
        ],
        widths=[1.0, 3.0, 11.0],
    )

    add_title(doc, "3.3 顶部状态栏和 Neo4j 入口", size=13)
    add_list(doc, [
        "品牌图标：位于左上角，用于形成系统识别，不参与数据操作。",
        "系统标题：显示“NLP 知识图谱智能问答系统”，让用户确认当前页面。",
        "系统副标题：说明系统能力为自然语言处理领域、知识图谱可视化、大模型增强问答。",
        "节点数量标签：页面加载时调用 /api/stats，显示数据库中节点总数，演示时可用于证明图谱规模。",
        "关系数量标签：页面加载时调用 /api/stats，显示数据库中关系总数，演示时可用于证明三元组数量。",
        "大模型标签：当 llm_enabled 为 true 时显示，表示后端可调用 LLM 增强回答。",
        "Neo4j 按钮：点击后新窗口打开 http://localhost:7474，用于进入 Neo4j Browser 查看底层图谱。",
    ])
    add_body(doc, "使用方式：进入页面后先观察节点数与关系数是否为 0。如果为 0，说明图谱尚未导入或后端连接的 Neo4j 数据库为空；如果 Neo4j 按钮打开失败，需检查 Neo4j 服务是否启动。")

    add_title(doc, "3.4 智能问答面板", size=13)
    add_body(doc, "智能问答面板位于页面左侧，由面板标题、能力标签、聊天记录区、示例问题区、输入框和发送按钮组成。其作用是把用户自然语言问题转为后端问答请求，并将回答与相关节点展示在同一界面中。")
    add_rows_table(
        doc,
        ["控件", "触发方式", "详细说明"],
        [
            ("智能问答标题", "页面展示", "提示当前左侧区域用于问答，不需要点击。"),
            ("KBQA + LLM 标签", "页面展示", "说明系统采用知识图谱问答和大模型增强的混合模式。"),
            ("聊天记录区", "滚动查看", "显示用户问题、系统回答、加载动画和相关节点标签。"),
            ("系统欢迎语", "页面初始化", "提示用户可以提问，也可以点击右侧节点查看关系网。"),
            ("用户气泡", "发送问题后生成", "显示用户提交的问题，靠右显示。"),
            ("系统气泡", "后端返回后生成", "显示系统答案，靠左显示，并可包含格式化文本。"),
            ("加载动画", "请求进行中显示", "三个跳动点表示系统正在等待后端回答。"),
        ],
        widths=[3.2, 3.2, 8.6],
    )

    add_title(doc, "3.5 示例问题按钮", size=13)
    add_body(doc, "示例问题按钮位于输入框上方，适合首次演示或快速测试。点击按钮后，系统会把按钮文本填入问题并立即提交，不需要再点击发送。")
    add_rows_table(
        doc,
        ["按钮文本", "对应意图", "使用效果"],
        [
            ("BERT 应用于什么任务", "application", "查询 BERT 通过 APPLIED_TO 等关系连接的下游任务。"),
            ("什么是 Transformer", "definition", "查询 Transformer 的描述、公式、特征和相关节点。"),
            ("GPT 是谁开发的", "inventor / developer", "查询 GPT 的研发机构或提出者关系。"),
            ("Attention 机制", "definition / related", "解释 Attention 并展示相关模型或概念。"),
        ],
        widths=[4.0, 3.5, 7.5],
    )
    add_body(doc, "使用方式：点击任意示例按钮，左侧聊天区会先显示用户问题，再出现加载动画；返回结果后，若后端识别到单个焦点实体，右侧图谱会自动切换到该实体的一跳子图。")

    add_title(doc, "3.6 输入框、发送按钮和等待状态", size=13)
    add_rows_table(
        doc,
        ["控件", "操作方式", "详细说明"],
        [
            ("问题输入框", "单击后输入文字", "占位提示为“输入你想了解的 NLP 问题...”，支持中文和英文实体名。"),
            ("Enter 键", "输入后按 Enter", "与点击发送按钮效果相同，会调用 sendQuestion。"),
            ("发送按钮", "点击", "提交当前问题。若输入为空或正在请求中，按钮不会重复提交。"),
            ("发送按钮变为 ...", "请求中自动显示", "表示 isAsking 为 true，系统正在等待 /api/ask 返回。"),
            ("输入框禁用", "请求中自动触发", "防止用户在一个请求未完成时连续提交多个问题。"),
            ("服务器连接失败提示", "后端异常时出现", "提示用户确认是否已启动 python qa_system.py。"),
        ],
        widths=[3.2, 3.3, 8.5],
    )
    add_body(doc, "用户输入问题后，前端会向 /api/ask 发送 POST 请求，请求体包含 question 和 session_id。session_id 保存在 localStorage 中，用于支持简单会话记忆和追问。")

    add_title(doc, "3.7 回答结果、相关节点和会话记忆", size=13)
    add_figure(doc, assets["qa_callouts"], "图 3.7.1 问答联动界面功能点标注图")
    add_rows_table(
        doc,
        ["结果元素", "显示条件", "功能说明"],
        [
            ("用户问题气泡", "用户提交后", "记录本轮问题，便于回看问答上下文。"),
            ("系统回答文本", "后端返回 answer 字段后", "展示图谱查询或 LLM 增强后的自然语言答案。"),
            ("相关节点标签", "返回 matched_nodes 时", "最多显示 5 个相关节点，点击标签可聚焦右侧子图。"),
            ("数学公式", "回答中包含公式时", "通过 MathJax 重新渲染，提高公式可读性。"),
            ("焦点实体联动", "返回 focus_entity 或单个实体时", "自动调用 focusOnEntity，切换到该实体子图。"),
            ("会话记忆", "同一 session_id 下", "保存最近若干轮问答，支持“它还用于什么”等追问。"),
        ],
        widths=[3.0, 4.0, 8.0],
    )
    add_body(doc, "如果后端返回 focus_entity，系统会优先聚焦该实体；如果没有 focus_entity 但识别到一个实体，也会自动切换到实体子图；如果有多个 matched_nodes，则只高亮相关节点，不强行切换。")

    add_title(doc, "3.8 图谱面板和面包屑导航", size=13)
    add_body(doc, "图谱面板位于页面右侧，用于显示全局图谱或局部子图。面板标题为“知识图谱可视化”，右上角为面包屑导航。")
    add_rows_table(
        doc,
        ["状态", "面包屑显示", "操作说明"],
        [
            ("全景模式", "全景图谱", "显示系统默认加载的全局节点与关系，默认限制 250 个节点。"),
            ("实体模式", "全景图谱 > 实体名 (n跳)", "说明当前正在查看某个实体的局部关系网络。"),
            ("点击全景图谱", "实体模式下可点击", "返回全局图谱，清空中心实体和禁用类型筛选。"),
            ("中心实体名称", "实体模式下显示", "显示当前子图中心，例如 Transformer (1跳)。"),
        ],
        widths=[3.2, 4.2, 7.6],
    )

    add_title(doc, "3.9 节点搜索和结果选择", size=13)
    add_figure(doc, assets["search"], "图 3.9.1 节点搜索与结果选择示意图")
    add_rows_table(
        doc,
        ["控件", "操作方式", "详细说明"],
        [
            ("搜索输入框", "输入关键词", "输入后调用 onSearch，200ms 防抖查询 /api/search。"),
            ("搜索结果下拉框", "输入后自动出现", "显示匹配实体，最多默认返回 15 条。"),
            ("颜色点", "结果项左侧", "表示实体类型颜色，与图例和节点颜色保持一致。"),
            ("实体名称", "结果项主体", "显示可选择的实体名，例如 Transformer、BERT。"),
            ("实体类型标签", "结果项右侧", "显示 Concept、Model、Task 等类型。"),
            ("点击搜索结果", "鼠标点击", "清空搜索框，隐藏下拉框，并聚焦该实体的局部子图。"),
            ("失焦隐藏", "输入框失去焦点", "延迟 150ms 隐藏结果，避免点击结果时过早消失。"),
        ],
        widths=[3.0, 3.6, 8.4],
    )
    add_body(doc, "搜索适合在全局图谱节点较多时快速定位实体。若输入后没有结果，应检查实体是否存在于图谱，或尝试使用英文名、缩写和别名。")

    add_title(doc, "3.10 深度选择、刷新、全景和导出", size=13)
    add_rows_table(
        doc,
        ["按钮/控件", "出现条件", "使用方式与功能说明"],
        [
            ("深度下拉框", "实体模式", "可选择 1跳、2跳、3跳。改变后自动刷新当前中心实体子图。"),
            ("1 跳", "深度选项", "仅显示中心实体直接相连的节点，适合概念解释和快速演示。"),
            ("2 跳", "深度选项", "显示中心实体二阶邻居，适合展示模型、任务、机构之间的扩展关系。"),
            ("3 跳", "深度选项", "显示更大范围关系，节点较多，适合证明图谱连通性。"),
            ("刷新按钮", "始终显示", "全景模式下重新加载 /api/graph；实体模式下重新加载当前子图。"),
            ("全景按钮", "实体模式", "返回全局图谱，等同 resetToFullGraph。"),
            ("导出按钮", "始终显示", "将当前 ECharts 图谱导出为 PNG 文件，文件名包含 graph、模式、实体名和时间戳。"),
        ],
        widths=[3.0, 2.8, 9.2],
    )
    add_body(doc, "导出按钮使用 ECharts getDataURL，导出背景为白色、像素倍率为 2，适合放入报告、PPT 和答辩材料。")

    add_title(doc, "3.11 图谱画布交互", size=13)
    add_figure(doc, assets["overview"], "图 3.11.1 全局知识图谱浏览界面")
    add_rows_table(
        doc,
        ["交互方式", "触发动作", "功能说明"],
        [
            ("鼠标滚轮", "缩放图谱", "放大或缩小图谱，便于观察密集节点或全局结构。"),
            ("鼠标拖动画布", "平移图谱", "移动视野，查看超出当前视口的节点。"),
            ("拖动节点", "移动节点位置", "节点可拖拽，便于手动整理局部布局。"),
            ("悬停节点", "显示 tooltip", "提示节点名称、类型和连接数。"),
            ("悬停关系边", "显示 tooltip", "提示关系类型，例如 APPLIED_TO、EVOLVED_FROM。"),
            ("单击节点", "打开节点详情浮层", "在右下角展示节点类型、名称、描述和操作按钮。"),
            ("双击节点", "展开关系网", "直接以该节点为中心加载实体子图。"),
            ("高亮邻接", "悬停或强调时", "突出当前节点的邻接节点和边，减少视觉干扰。"),
        ],
        widths=[3.2, 3.4, 8.4],
    )
    add_body(doc, "图谱布局采用 ECharts force 力导向布局。全景模式斥力较小，适合展示整体结构；实体模式斥力更大，适合展开局部关系。")

    add_title(doc, "3.12 节点详情浮层", size=13)
    add_figure(doc, assets["node_detail"], "图 3.12.1 节点详情浮层与操作按钮示意图")
    add_rows_table(
        doc,
        ["控件", "操作方式", "详细说明"],
        [
            ("关闭按钮 ×", "点击", "关闭节点详情浮层，不改变当前图谱视图。"),
            ("实体类型标签", "自动显示", "根据节点 type 显示类别，例如 Model、Concept，并使用对应颜色。"),
            ("节点名称", "自动显示", "显示 selectedNode.name，便于确认当前选中的实体。"),
            ("节点描述", "自动显示", "显示 selectedNode.description；若为空则显示“暂无描述信息”。"),
            ("展开关系网", "点击", "调用 focusOnEntity(selectedNode.name)，切换到该实体子图。"),
            ("问答", "点击", "自动生成“什么是 实体名”的问题并提交问答。"),
        ],
        widths=[3.0, 3.0, 9.0],
    )

    add_title(doc, "3.13 节点类型图例筛选", size=13)
    add_body(doc, "图例位于图谱区域左下角，标题为“节点类型（点击过滤）”。每一个图例项代表一种实体类型，包含颜色点和类型名称。")
    add_rows_table(
        doc,
        ["图例项", "操作", "功能说明"],
        [
            ("Concept", "点击切换", "显示或隐藏核心概念节点。"),
            ("Model", "点击切换", "显示或隐藏模型架构节点。"),
            ("Task", "点击切换", "显示或隐藏下游任务节点。"),
            ("Dataset", "点击切换", "显示或隐藏数据集节点。"),
            ("Organization", "点击切换", "显示或隐藏机构组织节点。"),
            ("Researcher", "点击切换", "显示或隐藏研究者节点。"),
            ("Framework", "点击切换", "显示或隐藏框架工具节点。"),
            ("Metric / Publication", "点击切换", "显示或隐藏评测指标和论文成果节点。"),
        ],
        widths=[3.6, 2.8, 8.6],
    )
    add_body(doc, "点击某个图例后，该类型会加入 disabledTypes 列表，图谱重新渲染时过滤该类型节点及相关边。再次点击同一类型，会恢复显示。")

    add_title(doc, "3.14 空状态、异常状态和响应式布局", size=13)
    add_rows_table(
        doc,
        ["状态", "出现条件", "处理方式"],
        [
            ("图谱加载中", "请求 /api/graph 或 /api/graph/entity 期间", "显示 spinner，防止用户误以为页面无响应。"),
            ("暂无图谱数据", "后端返回 nodes 为空", "提示用户先构建知识图谱或检查 Neo4j 数据。"),
            ("未找到实体", "实体子图接口返回空节点", "弹出 alert，提示未找到相关节点。"),
            ("问答连接失败", "POST /api/ask 异常", "聊天区显示“服务器连接失败，请确保后端已启动”。"),
            ("按钮禁用", "问答请求进行中", "发送按钮和输入框暂时禁用，避免重复提交。"),
            ("响应式布局", "屏幕宽度小于 1000px", "页面改为上下布局，节点详情浮层宽度缩小。"),
        ],
        widths=[3.0, 5.0, 7.0],
    )

    add_title(doc, "3.15 后端 API 功能", size=13)
    add_figure(doc, assets["api"], "图 3.15.1 后端接口与前端功能对应关系")
    add_rows_table(
        doc,
        ["接口", "方法", "功能说明"],
        [
            ("/api/health", "GET", "检查引擎、数据库和 LLM 状态，返回 online 或 degraded。"),
            ("/api/stats", "GET", "返回节点数、关系数、服务状态和大模型可用状态。"),
            ("/api/types", "GET", "返回实体类型、关系类型和颜色映射，供图例和节点上色使用。"),
            ("/api/graph", "GET", "返回全局图谱，支持 limit、types、relations 参数。"),
            ("/api/graph/entity/{name}", "GET", "返回某个实体的局部子图，支持 depth 1-3 和 limit。"),
            ("/api/search", "GET", "按 q 搜索实体，返回名称、类型、颜色和描述。"),
            ("/api/entities", "GET", "返回所有实体名称与数量，供调试和实体识别使用。"),
            ("/api/ask", "POST", "智能问答默认入口，自动选择规则或 LLM 增强流程。"),
            ("/api/ask/rule", "POST", "仅使用规则意图识别和图谱查询，适合无 API Key 环境。"),
            ("/api/ask/smart", "POST", "强制使用 LLM 增强问答，LLM 不可用时返回 503。"),
        ],
        widths=[4.2, 1.6, 9.2],
    )
    add_body(doc, "问答响应字段包括 answer、entities、relations、session_id、cypher、intent、focus_entity、llm_enhanced、graph_record_count、graph_hit、query_stage、matched_nodes。前端主要使用 answer、matched_nodes、entities 和 focus_entity。")

    add_title(doc, "3.16 数据构建功能", size=13)
    add_figure(doc, assets["data_pipeline"], "图 3.16.1 数据构建、清洗与图谱入库流程图")
    add_rows_table(
        doc,
        ["脚本或文件", "功能", "输出或影响"],
        [
            ("init_dirs.py", "创建基础目录", "data、corpus、web 等目录结构"),
            ("crawler.py", "抓取 NLP 相关百科或公开资料", "wiki_entities.csv、wiki_relations.csv 等补充数据"),
            ("ner_extractor.py", "从非结构化文本中识别实体和关系", "实体候选、关系候选、抽取日志"),
            ("nlp_knowledge_base.py", "维护高质量核心实体和关系", "可靠的主数据来源"),
            ("data_generator.py", "生成清洗数据并扩展关系", "extended_entities.csv、extended_relations.csv"),
            ("data_cleaner.py", "过滤噪声实体和无效关系", "nlp_entities_clean.csv、nlp_relations_clean.csv"),
            ("kg_builder.py", "导入 Neo4j 并统计图谱", "Neo4j 节点、关系、统计日志"),
            ("main.py", "串联全流程", "一键执行或按步骤执行"),
            ("qa_benchmark.py", "批量测试问答命中与兜底", "问答评估结果和命中率统计"),
        ],
        widths=[3.8, 4.9, 6.4],
    )
    add_body(doc, "数据质量控制的核心原则是：关系两端必须存在于实体表；关系类型使用大写下划线格式；优先保留高质量知识库中的节点描述、别名、公式和特征字段；尽量减少孤立节点。")

    doc.add_page_break()
    add_title(doc, "3.17 问答意图识别与关系模板", size=13)
    add_body(doc, "系统问答不是简单把问题交给大模型，而是先在后端进行实体识别和意图识别。识别完成后，系统会根据意图选择相应的 Cypher 查询模板，再将图谱结果格式化为答案。这样可以让回答尽量基于图谱中的结构化事实。")
    add_rows_table(
        doc,
        ["意图类型", "常见问法或关键词", "优先查询关系", "示例问题"],
        [
            ("definition", "什么是、介绍、解释、定义", "节点属性 + 任意相关关系", "什么是 Transformer？"),
            ("application", "应用、用于、任务、能做什么、场景", "APPLIED_TO", "BERT 应用于什么任务？"),
            ("evolution", "基于、演化、演进、来源、前身", "EVOLVED_FROM", "BERT 基于什么模型？"),
            ("inventor", "谁提出、谁开发、哪个公司、发明者", "DEVELOPED_BY / INVENTED_BY", "GPT 是谁开发的？"),
            ("contains", "包含、组成、有哪些部分、结构", "CONTAINS / USES", "Transformer 包含什么结构？"),
            ("related", "关系、联系、相关、之间", "RELATED_TO + 多关系查询", "Transformer 和 Attention 有什么关系？"),
            ("comparison", "区别、比较、相同点、不同点", "两实体分别查询后综合", "BERT 和 GPT 有什么区别？"),
            ("general", "无法明确分类", "定义查询兜底", "介绍一下 NLP 相关知识"),
        ],
        widths=[2.4, 4.0, 4.5, 4.1],
    )
    add_body(doc, "例如用户提问“BERT 应用于什么任务”，后端先从实体缓存和别名表中匹配到 BERT，再根据“应用、任务”等关键词识别为 application 意图，随后优先查询 APPLIED_TO 关系，并把查询结果整理成“BERT 的常见应用方向包括……”这样的回答。")
    add_body(doc, "若用户只输入实体名，例如“Transformer”，系统会把它视为 definition 类问题；若用户输入“它还用于什么”，系统会读取同一 session_id 下的最近上下文，把“它”解析为上一轮焦点实体。")

    add_title(doc, "3.18 典型操作流程一：从首页进入实体子图", size=13)
    add_rows_table(
        doc,
        ["步骤", "用户操作", "系统响应", "注意事项"],
        [
            ("1", "打开首页", "自动请求 /api/stats、/api/types、/api/graph", "若加载失败，检查后端是否启动"),
            ("2", "观察顶部节点数和关系数", "确认图谱已有数据", "节点或关系为 0 时需重新构建图谱"),
            ("3", "在搜索框输入 Transformer", "下拉框返回匹配节点", "支持中文、英文和部分别名"),
            ("4", "点击 Transformer 搜索结果", "右侧图谱切换为 Transformer 一跳子图", "面包屑显示实体名和跳数"),
            ("5", "选择 2 跳或 3 跳", "子图扩展更多相邻节点", "节点较多时可拖动画布和滚轮缩放"),
            ("6", "点击全景按钮", "返回默认全局图谱", "清空中心实体和禁用类型筛选"),
        ],
        widths=[1.0, 4.0, 5.0, 5.0],
    )
    add_body(doc, "该流程适合答辩中展示图谱结构：先通过搜索定位核心模型，再通过深度选择展示其周围任务、论文、机构和概念，最后回到全局图谱证明系统并非只有局部数据。")

    add_title(doc, "3.19 典型操作流程二：从问答到图谱导出", size=13)
    add_rows_table(
        doc,
        ["步骤", "用户操作", "系统响应", "可展示点"],
        [
            ("1", "点击“什么是 Transformer”示例按钮", "问题自动提交，按钮和输入框进入等待状态", "说明示例问题按钮可直接触发问答"),
            ("2", "等待系统回答", "左侧显示定义、相关节点；右侧切换到 Transformer 子图", "说明问答与图谱联动"),
            ("3", "点击相关节点 BERT 或 GPT", "右侧聚焦该实体关系网", "说明回答结果可继续探索"),
            ("4", "单击图谱中的某个节点", "弹出节点详情浮层", "说明节点可查看类型、名称和描述"),
            ("5", "点击“问答”按钮", "自动提问“什么是 节点名”", "说明节点详情和问答入口联通"),
            ("6", "点击导出按钮", "下载当前图谱 PNG", "说明可用于报告和 PPT"),
        ],
        widths=[1.0, 4.3, 5.1, 4.6],
    )
    add_body(doc, "该流程适合展示系统闭环：用户自然语言提问、系统结构化查询、图谱自动定位、节点详情继续提问、最终导出可视化结果。")

    doc.add_page_break()
    add_title(doc, "3.20 前端功能函数说明", size=13)
    add_body(doc, "前端功能集中在 index.html 的 Vue setup 中。每一个按钮或界面状态都对应一个明确函数，便于维护和排查。")
    add_rows_table(
        doc,
        ["函数名", "触发来源", "功能说明"],
        [
            ("fetchStats", "页面初始化", "调用 /api/stats 获取节点数、关系数和大模型状态，刷新顶部状态条。"),
            ("fetchTypes", "页面初始化", "调用 /api/types 获取实体颜色映射，供图例和节点着色使用。"),
            ("fetchFullGraph", "初始化、刷新、全景按钮", "调用 /api/graph 获取全局图谱，并重置为 full 模式。"),
            ("fetchEntitySubgraph", "搜索结果、节点双击、相关节点、展开关系网", "调用 /api/graph/entity/{name} 获取实体局部子图。"),
            ("renderGraph", "图谱数据变化或图例筛选", "根据 graphData 和 disabledTypes 重新绘制 ECharts 图谱。"),
            ("highlightNodes", "问答返回多个相关节点", "在全局图中高亮 matched_nodes，帮助用户定位答案相关实体。"),
            ("toggleType", "点击图例项", "把实体类型加入或移出 disabledTypes，实现类型过滤。"),
            ("refreshGraph", "刷新按钮或深度变化", "全景模式重新取全局图，实体模式重新取当前实体子图。"),
            ("resetToFullGraph", "全景按钮或面包屑", "恢复默认全景图谱。"),
        ],
        widths=[3.3, 4.3, 7.4],
    )
    add_rows_table(
        doc,
        ["函数名", "触发来源", "功能说明"],
        [
            ("focusOnEntity", "相关节点、搜索结果、节点详情", "关闭详情浮层并以指定实体为中心加载子图。"),
            ("exportGraph", "导出按钮", "调用 ECharts getDataURL，将当前图谱保存为 PNG 文件。"),
            ("onSearch", "搜索框输入", "防抖 200ms 后请求 /api/search，更新搜索结果。"),
            ("onSearchBlur", "搜索框失焦", "延迟隐藏下拉框，避免点击结果时丢失焦点。"),
            ("selectSearchResult", "点击搜索结果", "清空搜索框并聚焦所选实体。"),
            ("askQuestion", "示例问题按钮", "将示例文本写入输入框并调用 sendQuestion。"),
            ("askAboutNode", "节点详情问答按钮", "自动生成“什么是 节点名”并发送。"),
            ("sendQuestion", "发送按钮或 Enter 键", "提交 /api/ask，处理回答、相关节点、图谱联动和异常提示。"),
            ("formatBotText", "回答渲染", "转义 HTML、处理换行、渲染加粗文本，避免内容显示混乱。"),
        ],
        widths=[3.3, 4.3, 7.4],
    )

    add_title(doc, "3.21 后端核心功能函数说明", size=13)
    add_body(doc, "后端主要由 KBQAEngine 类和 FastAPI 路由组成。KBQAEngine 负责连接 Neo4j、构建图谱返回数据、识别实体和意图、执行查询、格式化答案、维护会话上下文。")
    add_rows_table(
        doc,
        ["功能函数", "所属模块", "详细说明"],
        [
            ("get_full_graph", "KBQAEngine", "读取节点与关系，返回适合 ECharts 渲染的 nodes、links、categories。"),
            ("get_entity_subgraph", "KBQAEngine", "按中心实体和 depth 查询局部子图，支持 1 至 3 跳。"),
            ("search_entities", "KBQAEngine", "按关键词搜索实体，返回名称、类型、颜色和描述。"),
            ("extract_entities", "KBQAEngine", "从用户问题中匹配实体名和别名。"),
            ("match_intent", "KBQAEngine", "结合关键词、语义原型和会话上下文识别意图。"),
            ("_fallback_cypher", "KBQAEngine", "根据实体和意图生成兜底 Cypher 查询。"),
            ("_run_graph_queries", "KBQAEngine", "执行实体对应的图谱查询，并记录命中状态。"),
            ("format_answer", "KBQAEngine", "把图谱结果整理为中文自然语言答案。"),
            ("answer_question_rule_based", "KBQAEngine", "只用规则和图谱完成问答。"),
            ("answer_question_llm", "KBQAEngine", "结合 LLM 意图理解或答案增强。"),
            ("answer_question", "KBQAEngine", "默认问答入口，根据配置决定使用规则或 LLM。"),
            ("_remember_session", "KBQAEngine", "保存最近对话、实体和意图，用于追问。"),
        ],
        widths=[3.5, 3.2, 8.3],
    )

    doc.add_page_break()
    add_title(doc, "3.22 数据文件与运行产物说明", size=13)
    add_body(doc, "系统运行过程中会产生多类数据文件。理解这些文件有助于定位问题，也便于在报告中说明数据来源和规模。")
    add_rows_table(
        doc,
        ["文件名", "当前用途", "说明"],
        [
            ("data/nlp_entities.csv", "原始实体数据", "包含更多候选实体，可能有噪声，用于对比清洗前后效果。"),
            ("data/nlp_relations.csv", "原始关系数据", "包含原始关系候选，可能存在大小写混乱和无效端点。"),
            ("data/nlp_entities_clean.csv", "清洗后实体主数据", "当前导入和统计主要依据，共 246 行。"),
            ("data/nlp_relations_clean.csv", "清洗后关系主数据", "当前导入和统计主要依据，共 1678 行。"),
            ("data/extended_entities.csv", "扩展实体数据", "由 data_generator.py 根据知识库与规则生成。"),
            ("data/extended_relations.csv", "扩展关系数据", "包含逻辑扩展后的关系。"),
            ("data/wiki_entities.csv", "爬虫补充实体", "可选爬虫模块输出。"),
            ("data/wiki_relations.csv", "爬虫补充关系", "可选爬虫模块输出。"),
            ("kg_build.log", "构建日志", "记录图谱构建过程、数量统计和错误信息。"),
            ("browser-test-*.png", "界面截图", "用于报告、展示和视觉检查。"),
        ],
        widths=[4.2, 3.2, 7.6],
    )
    add_body(doc, "清洗后数据是系统演示的核心依据。如果需要重新生成，应先备份 data 目录，然后运行 main.py 或分步运行 data_generator.py、data_cleaner.py、kg_builder.py。")

    add_title(doc, "3.23 常见问题与排查", size=13)
    add_rows_table(
        doc,
        ["问题现象", "可能原因", "排查和解决方式"],
        [
            ("页面打开但节点数为 0", "Neo4j 数据库为空或连接到错误库", "运行 kg_builder.py，检查 config.py 中 Neo4j 地址和密码。"),
            ("前端提示服务器连接失败", "qa_system.py 未启动或端口不是 8000", "启动 python qa_system.py，确认浏览器可访问 /api/health。"),
            ("Neo4j 按钮打不开", "Neo4j Browser 未启动", "启动 Neo4j 服务并访问 http://localhost:7474。"),
            ("搜索没有结果", "关键词不在实体表或别名未覆盖", "尝试英文名、缩写，或在 nlp_knowledge_base.py 中补充别名。"),
            ("导出图片为空", "图谱尚未渲染或浏览器阻止下载", "先刷新图谱，确认页面出现节点后再点击导出。"),
            ("问答只返回兜底答案", "图谱未命中或实体识别失败", "检查实体名是否存在，查看返回的 entities 和 graph_hit。"),
            ("LLM 标签不显示", "模型 API Key 未配置或服务不可用", "使用规则问答即可演示，或配置对应模型环境变量。"),
            ("远端连接偶发断开", "网络或 SSH 握手不稳定", "重新执行 ssh ccjm，连接成功后再进入项目目录。"),
        ],
        widths=[4.0, 4.5, 6.5],
    )

    add_title(doc, "3.24 答辩演示建议流程", size=13)
    add_body(doc, "为了在有限时间内展示系统完整性，建议按“规模证明—图谱浏览—问答联动—功能细节—导出结果”的顺序演示。")
    add_rows_table(
        doc,
        ["演示顺序", "演示内容", "讲解重点"],
        [
            ("1", "展示顶部节点数和关系数", "说明系统不是空壳，关系数远超 300 条三元组要求。"),
            ("2", "展示全局图谱", "说明节点颜色代表不同实体类型，图谱可以缩放和拖拽。"),
            ("3", "搜索 Transformer 并进入子图", "说明支持实体定位、局部关系探索和深度切换。"),
            ("4", "点击节点查看详情", "说明节点有类型、描述和继续操作入口。"),
            ("5", "提问“什么是 Transformer”", "说明 KBQA 能把问题转成图谱查询并联动子图。"),
            ("6", "点击相关节点标签", "说明回答结果可继续探索。"),
            ("7", "点击图例隐藏某类节点", "说明支持按类型过滤。"),
            ("8", "点击导出", "说明图谱结果可作为报告图片。"),
            ("9", "展示 API 或代码模块", "说明后端具备可维护接口，不只是静态页面。"),
        ],
        widths=[2.0, 5.0, 8.0],
    )
    add_body(doc, "演示时应尽量保持浏览器窗口为宽屏状态，使左侧问答区和右侧图谱区同时可见。若在较小屏幕上展示，页面会自动切换为上下布局，讲解时需要先说明这是响应式适配效果，而不是功能缺失。")
    add_body(doc, "建议提前准备 3 个稳定问题：一个定义类问题、一个应用关系问题、一个开发机构问题。这样可以覆盖图谱命中、子图联动和答案标签跳转三个核心卖点。若现场网络不稳定，可优先使用规则问答接口和本地图谱数据完成演示。")

    doc.add_page_break()
    add_title(doc, "3.25 问答接口返回字段解释", size=13)
    add_body(doc, "前端调用 /api/ask 后，会根据返回字段决定聊天区显示内容、图谱是否联动、节点是否高亮。下面列出主要返回字段，便于调试和说明系统内部逻辑。")
    add_rows_table(
        doc,
        ["字段名", "类型", "用途说明"],
        [
            ("answer", "string", "最终展示给用户的中文回答，是聊天气泡的主体内容。"),
            ("entities", "list[string]", "从问题中识别出的实体名称，如 Transformer、BERT。"),
            ("relations", "list[dict]", "图谱查询得到的关系记录，供调试和扩展展示使用。"),
            ("session_id", "string", "会话编号，用于保存最近上下文，支持追问。"),
            ("cypher", "string", "后端实际使用或兜底生成的 Cypher 查询语句。"),
            ("intent", "string", "识别出的问答意图，如 definition、application、evolution。"),
            ("focus_entity", "string", "建议前端聚焦的实体；存在时优先切换到该实体子图。"),
            ("llm_enhanced", "bool", "回答是否使用了大模型增强。"),
            ("graph_record_count", "int", "图谱查询记录数，用于判断图谱命中程度。"),
            ("graph_hit", "bool", "是否命中图谱。为 false 时说明主要走兜底回答。"),
            ("query_stage", "string", "查询阶段标记，例如 graph_hit、fallback、error 等。"),
            ("matched_nodes", "list[string]", "与答案相关的节点，前端显示为“相关节点”标签。"),
        ],
        widths=[3.1, 2.4, 9.5],
    )
    add_body(doc, "调试时可重点观察 intent、entities、graph_hit 和 matched_nodes。如果 entities 为空，说明实体识别未命中；如果 graph_hit 为 false，说明图谱中缺少对应关系或查询模板没有覆盖该问题。")

    doc.add_page_break()
    add_title(doc, "3.26 问答示例库与预期效果", size=13)
    add_body(doc, "以下问题可作为答辩或验收时的测试题。它们覆盖定义、应用、开发者、演进、组成、关系、比较和兜底等多类场景。")
    add_rows_table(
        doc,
        ["序号", "测试问题", "测试目标", "预期效果"],
        [
            (1, "什么是 Transformer？", "定义问答", "返回描述并聚焦 Transformer 子图。"),
            (2, "BERT 应用于什么任务？", "应用关系", "返回命名实体识别、文本分类等任务。"),
            (3, "GPT 是谁开发的？", "开发机构", "返回 OpenAI 等相关机构。"),
            (4, "BERT 基于什么模型？", "模型演进", "返回 Transformer 或相关上游模型。"),
            (5, "Transformer 包含什么结构？", "组成关系", "返回 Attention、Encoder、Decoder 等相关节点。"),
            (6, "Attention 和 Transformer 有什么关系？", "实体关系", "返回二者的直接或间接关联。"),
            (7, "BERT 和 GPT 有什么区别？", "比较问答", "分别查询两者信息后综合回答。"),
            (8, "什么是 LoRA？", "兜底增强", "图谱不足时使用 LLM 或规则兜底解释。"),
            (9, "它还可以做什么？", "会话追问", "结合上一轮焦点实体继续回答。"),
            (10, "SQuAD 用来评测什么？", "数据集关系", "返回阅读理解、问答等评测任务。"),
        ],
        widths=[1.0, 4.3, 3.2, 6.5],
    )
    add_body(doc, "建议演示时先选择图谱命中率高的问题，例如 Transformer、BERT、GPT，再展示一个兜底问题，说明系统既能利用结构化知识，也能在图谱信息不足时给出补充回答。")

    doc.add_page_break()
    add_title(doc, "3.27 图片尺寸与报告素材规范", size=13)
    add_body(doc, "本说明书中的所有插图均按统一尺寸处理。原始系统截图和新增示意图都统一为 1440×900 像素，插入 Word 时使用相同显示宽度和高度，保证不同页面中的图片视觉大小一致。")
    add_rows_table(
        doc,
        ["图片类别", "源文件或生成方式", "统一尺寸", "用途"],
        [
            ("系统总体框架图", "脚本生成", "1440×900", "说明系统分层架构。"),
            ("构建流程图", "脚本生成", "1440×900", "说明数据到问答的处理流程。"),
            ("全局图谱截图", "docs/assets/knowledge-graph-overview.png", "1440×900", "展示首页全景图谱。"),
            ("问答联动截图", "docs/assets/qa-transformer-subgraph.png", "1440×900", "展示 Transformer 问答和子图联动。"),
            ("功能标注图", "基于截图二次标注", "1440×900", "解释按钮、输入框和图谱工具栏。"),
            ("搜索示意图", "脚本生成", "1440×900", "说明节点搜索下拉框。"),
            ("节点详情示意图", "脚本生成", "1440×900", "说明节点详情浮层按钮。"),
            ("API对应关系图", "脚本生成", "1440×900", "说明前后端接口映射。"),
            ("数据流程图", "脚本生成", "1440×900", "说明数据构建与入库流程。"),
        ],
        widths=[3.4, 5.0, 2.5, 4.1],
    )
    add_body(doc, "如果后续继续补图，建议先将图片裁剪或缩放到 16:10 比例，再按 1440×900 保存。插入文档时使用相同的宽高，避免出现有的截图大、有的截图小的问题。")

    add_title(doc, "四、人员安排")
    add_title(doc, "4.1 人员分工", size=13)
    add_rows_table(
        doc,
        ["人员", "任务描述"],
        [
            ("陈佳梦", "完成项目选题、需求分析、课程知识体系整理和本体结构设计。"),
            ("陈佳梦", "设计实体类别、关系类型、实体字段和图谱规模指标。"),
            ("陈佳梦", "编写数据生成、清洗、Neo4j 导入、主流程调度等核心代码。"),
            ("陈佳梦", "实现 FastAPI 问答服务、实体识别、意图识别、Cypher 查询和 LLM 增强流程。"),
            ("陈佳梦", "开发 Web 前端页面，包括聊天区、图谱区、搜索、导出、图例筛选和节点详情。"),
            ("陈佳梦", "整理运行清单、答辩材料、效果截图和系统说明文档。"),
        ],
        widths=[3.0, 12.0],
    )
    add_title(doc, "4.2 详细内容安排", size=13)
    add_list(doc, [
        "知识体系设计：围绕 NLP 课程建立 Concept、Model、Task、Dataset、Organization、Researcher、Framework、Metric、Publication 等实体类别。",
        "关系体系设计：建立 APPLIED_TO、EVOLVED_FROM、DEVELOPED_BY、CONTAINS、USES、TRAINED_ON、EVALUATED_BY 等关系类型。",
        "数据建设：结合高质量知识库、课程语料、可选爬虫和抽取脚本生成图谱数据。",
        "质量治理：清理无意义实体、长文本误识别实体、关系端点缺失和关系类型大小写混乱问题。",
        "后端服务：实现图谱统计、图谱查询、节点搜索、局部子图和问答 API。",
        "前端展示：实现左右分栏布局、问答输入、图谱可视化、节点详情、图例筛选、导出等交互。",
        "远端演示：通过 ssh ccjm 验证 dlp14 主机环境，并准备可运行目录。",
        "文档交付：按系统说明书模板整理为可阅读、可复现、可答辩的说明文档。",
    ])

    add_title(doc, "五、创新性和实用性")
    add_title(doc, "5.1 实用性", size=13)
    add_list(doc, [
        "学习复习实用：把零散 NLP 概念整理为图谱，帮助学生从模型、任务、论文和机构等维度复习。",
        "查询定位实用：节点搜索、图例筛选和局部子图能快速定位知识点，减少手工翻找资料时间。",
        "答辩展示实用：图谱导出功能可直接生成 PNG，便于插入课程报告和 PPT。",
        "运行部署实用：项目包含启动脚本、运行清单、依赖文件和远端环境，便于复现。",
        "问答交互实用：自然语言问题可直接触发图谱查询，对不熟悉 Cypher 的用户更友好。",
    ])
    add_title(doc, "5.2 创新性", size=13)
    add_list(doc, [
        "图谱与问答融合：系统不是只展示静态图，而是把图谱查询结果组织成自然语言答案。",
        "LLM 增强但不完全依赖 LLM：优先使用图谱命中结果，命中不足时才使用大模型增强，减少幻觉风险。",
        "问答与图谱联动：回答问题后自动聚焦相关节点，帮助用户从答案继续探索知识网络。",
        "数据质量治理闭环：针对原始数据噪声进行分析、清洗、重建和关系扩展，使图谱更适合演示。",
        "多层次可视化交互：支持全景图谱、实体子图、深度选择、类型筛选、节点详情和导出。",
    ])

    add_title(doc, "六、总结")
    add_body(doc, f"自然语言处理课程知识图谱智能问答系统完成了从数据整理、实体关系设计、数据清洗、Neo4j 入库、后端 API、前端可视化到智能问答的完整闭环。当前清洗数据包含 {len(entity_rows)} 个实体和 {len(relation_rows)} 条关系，明显超过课程设计对三元组数量的基础要求。")
    add_body(doc, "从用户角度看，系统提供了完整的操作入口：顶部状态栏用于确认系统规模和大模型状态，左侧问答区用于自然语言提问，右侧图谱区用于浏览、搜索、筛选、展开、导出和查看节点详情。每个按钮都对应明确的数据请求或界面状态变化。")
    add_body(doc, "后续优化方向包括：引入更强的中文实体链接模型，提高非结构化抽取质量；补充问答评估集，统计命中率、召回率、响应延迟和兜底率；使用 Docker Compose 统一部署 FastAPI、Neo4j 和前端静态资源；增加用户登录、历史记录导出和更完整的图谱编辑功能。")

    doc.save(DOCX_PATH)
    return DOCX_PATH


if __name__ == "__main__":
    print(build_doc())
