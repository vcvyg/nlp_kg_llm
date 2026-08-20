"""
OCR 文本预处理器
目标：在实体/关系抽取前，先清洗扫描 OCR 导出的 txt，降低乱码/断行/无关噪声带来的污染。
"""

from __future__ import annotations

import os
import re
from typing import Tuple, Dict


PAGE_MARKER_RE = re.compile(r"^\s*≦\s*\d+\s*≧\s*$")
CHAPTER_RE = re.compile(r"^\s*第\s*\d+\s*章")


def _fix_common_ocr_errors(text: str) -> str:
    """修复高频 OCR 误识别（可持续扩展）。"""
    replacements = {
        "检素": "检索",
        "项自": "项目",
        "自前": "目前",
        "头雁效应": "头雁效应",  # 占位，便于后续扩展
        "naturallanguageprocessing": "natural language processing",
        "computationallinguistic": "computational linguistics",
        "POStagging": "POS tagging",
        "namedentity": "named entity",
        "dependencyparsing": "dependency parsing",
        "semanticrolelabeling": "semantic role labeling",
        "semanticdependency": "semantic dependency",
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    return text


def _normalize_spaces(text: str) -> str:
    # 统一空白
    text = text.replace("\u3000", " ")
    text = re.sub(r"[ \t]+", " ", text)

    # 去掉中文字符之间的空格（OCR 常见断裂），但保留换行
    text = re.sub(r"(?<=[\u4e00-\u9fff])[ \t]+(?=[\u4e00-\u9fff])", "", text)

    # 去掉中文标点前空格
    text = re.sub(r"[ \t]+([，。！？；：、）】》])", r"\1", text)
    # 去掉中文左括号后空格
    text = re.sub(r"([（【《])[ \t]+", r"\1", text)

    # 英文和中文之间补一个空格（便于后续模型切分）
    text = re.sub(r"(?<=[A-Za-z0-9])(?=[\u4e00-\u9fff])", " ", text)
    text = re.sub(r"(?<=[\u4e00-\u9fff])(?=[A-Za-z0-9])", " ", text)

    return text


def _remove_front_matter(lines: list[str]) -> Tuple[list[str], int]:
    """
    去掉前置封面/作者简介/目录等区域：尽量从正文里的“第1章绪论”开始保留。
    若未找到，则原样返回。
    """
    def norm(s: str) -> str:
        return re.sub(r"\s+", "", s)

    chapter1_indices = []
    exact_body_indices = []

    for i, line in enumerate(lines):
        n = norm(line)
        if re.match(r"^第1章", n):
            chapter1_indices.append(i)
        if re.match(r"^第1章绪论$", n):
            exact_body_indices.append(i)

    def chapter_nums_in_window(start_idx: int, window: int = 120) -> set[int]:
        nums: set[int] = set()
        for line in lines[start_idx:start_idx + window]:
            m = re.match(r"^\s*第\s*(\d+)\s*章", line)
            if m:
                try:
                    nums.add(int(m.group(1)))
                except ValueError:
                    continue
        return nums

    # 优先选择候选中“看起来不是目录段”的位置：
    # 若后续窗口中出现多个不同章号，通常是目录而非正文。
    candidates = sorted(set(exact_body_indices + chapter1_indices))
    for start in candidates:
        nums = chapter_nums_in_window(start)
        if len(nums) >= 3:
            continue
        return lines[start:], start

    if candidates:
        start = candidates[0]
        return lines[start:], start

    return lines, 0


def _remove_reference_blocks(lines: list[str]) -> Tuple[list[str], int]:
    """删除“参考文献”区块直到下一章开头，减少无关人名污染。"""
    result: list[str] = []
    skipping = False
    removed = 0

    for line in lines:
        s = line.strip()

        if not skipping and s == "参考文献":
            skipping = True
            removed += 1
            continue

        if skipping:
            if CHAPTER_RE.match(s):
                skipping = False
                result.append(line)
            else:
                removed += 1
            continue

        result.append(line)

    return result, removed


def _merge_broken_lines(lines: list[str]) -> list[str]:
    """
    合并 OCR 的段内断行：
    - 前行不是句末标点，且后行不是章节/标题时，尝试拼接。
    """
    merged: list[str] = []
    buffer = ""

    def is_sentence_end(s: str) -> bool:
        return bool(re.search(r"[。！？；.!?;：:]$", s))

    def is_heading(s: str) -> bool:
        s2 = s.strip()
        return (
            CHAPTER_RE.match(s2) is not None
            or s2.startswith("习题")
            or s2.startswith("目录")
            or s2.startswith("前言")
            or s2.startswith("内容提要")
        )

    for raw in lines:
        line = raw.strip()
        if not line:
            if buffer:
                merged.append(buffer)
                buffer = ""
            continue

        if PAGE_MARKER_RE.match(line):
            # 直接丢弃页码标记
            continue

        # 丢弃单独的罗马数字页眉页脚
        if re.fullmatch(r"[IVXLC]+", line) and len(line) <= 6:
            continue

        # 丢弃纯符号行
        if re.fullmatch(r"[-_=*~·.]+", line):
            continue

        if not buffer:
            buffer = line
            continue

        if is_sentence_end(buffer) or is_heading(line):
            merged.append(buffer)
            buffer = line
        else:
            # 句内拼接
            if re.match(r"^[，。！？；：、）】》]", line):
                buffer = f"{buffer}{line}"
            else:
                buffer = f"{buffer} {line}"

    if buffer:
        merged.append(buffer)

    return merged


def _drop_dense_toc_lines(lines: list[str]) -> list[str]:
    """
    删除目录被错误拼接成的超长行（常见于 doc/docx 转 txt 或 OCR 文本）。
    规则：同一行出现大量“第X章”标记，且行很长，基本可判定为目录聚合行。
    """
    cleaned: list[str] = []
    for line in lines:
        chapter_hits = len(re.findall(r"第\s*\d+\s*章", line))
        if chapter_hits >= 4 and len(line) >= 200:
            continue
        if "目录" in line and chapter_hits >= 2:
            continue
        cleaned.append(line)
    return cleaned


def preprocess_ocr_text(text: str) -> Tuple[str, Dict]:
    lines = text.splitlines()
    original_line_count = len(lines)

    # 1) 去前置封面/目录
    lines, front_removed = _remove_front_matter(lines)

    # 2) 去参考文献区块
    lines, ref_removed = _remove_reference_blocks(lines)

    # 3) 合并断行并去页码噪声
    lines = _merge_broken_lines(lines)
    lines = _drop_dense_toc_lines(lines)

    # 4) 文本层归一化与错字修复
    cleaned = "\n".join(lines)
    cleaned = _normalize_spaces(cleaned)
    cleaned = _fix_common_ocr_errors(cleaned)

    # 5) 清理多余空行
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    cleaned = cleaned.strip() + "\n"

    report = {
        "original_line_count": original_line_count,
        "cleaned_line_count": len(cleaned.splitlines()),
        "removed_front_lines": front_removed,
        "removed_reference_lines": ref_removed,
        "original_char_count": len(text),
        "cleaned_char_count": len(cleaned),
    }
    return cleaned, report


def preprocess_ocr_file(input_path: str, output_path: str | None = None) -> Tuple[str, Dict]:
    if output_path is None:
        root, ext = os.path.splitext(input_path)
        output_path = f"{root}_clean{ext}"

    with open(input_path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()

    cleaned, report = preprocess_ocr_text(text)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(cleaned)

    report["input_path"] = input_path
    report["output_path"] = output_path
    return output_path, report


if __name__ == "__main__":
    sample = r"d:\知识工程课程设计\corpus\[OCR]_nlp_textbook_20260406_2113.txt"
    if os.path.exists(sample):
        out, rep = preprocess_ocr_file(sample)
        print("OCR 清洗完成:")
        for k, v in rep.items():
            print(f"- {k}: {v}")
    else:
        print(f"未找到示例文件: {sample}")
