"""
项目总览 - 检查所有文件是否创建成功
"""
import os

print("="*70)
print(" "*15 + "NLP知识图谱项目文件检查")
print("="*70)

# 核心代码文件
core_files = {
    'main.py': '主控程序（一键运行）',
    'config.py': '配置文件',
    'requirements.txt': 'Python依赖列表',
    'init_dirs.py': '初始化目录结构',
    'crawler.py': '维基百科爬虫',
    'ner_extractor.py': 'NLP实体关系抽取',
    'kg_builder.py': '知识图谱构建器',
    'qa_system.py': '智能问答系统API',
    'data_generator.py': '扩展数据生成器',
    'index.html': 'Web前端界面',
}

# 文档文件
doc_files = {
    'README.md': '完整使用文档',
    '快速开始.md': '快速开始指南',
    '运行清单.md': '运行检查清单',
    'NLP课程知识图谱_卓越级落地实施方案.md': '原始需求文档',
    '课程设计要求.md': '课程要求文档',
}

print("\n【核心代码文件】")
print("-"*70)
for filename, desc in core_files.items():
    exists = "✅" if os.path.exists(filename) else "❌"
    print(f"{exists} {filename:25} - {desc}")

print("\n【文档文件】")
print("-"*70)
for filename, desc in doc_files.items():
    exists = "✅" if os.path.exists(filename) else "❌"
    print(f"{exists} {filename:45} - {desc}")

# 检查目录
directories = ['data', 'corpus', 'web']
print("\n【目录结构】")
print("-"*70)
for dirname in directories:
    exists = "✅" if os.path.exists(dirname) else "❌ (运行init_dirs.py创建)"
    print(f"{exists} {dirname}/")

print("\n" + "="*70)
print(" "*20 + "文件检查完成")
print("="*70)

# 统计
total_files = len(core_files) + len(doc_files)
existing_files = sum(1 for f in list(core_files.keys()) + list(doc_files.keys()) if os.path.exists(f))

print(f"\n文件统计: {existing_files}/{total_files} 个文件已创建")

if existing_files == total_files:
    print("\n✅ 所有文件已就绪！")
    print("\n下一步:")
    print("  1. 修改 config.py 中的Neo4j密码")
    print("  2. 运行 'python init_dirs.py' 创建目录")
    print("  3. 运行 'python main.py' 开始构建知识图谱")
else:
    print("\n⚠️ 部分文件缺失，请检查创建过程")

print("\n" + "="*70 + "\n")
