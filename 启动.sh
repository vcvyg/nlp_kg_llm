#!/bin/bash
# NLP知识图谱自动化构建系统 - Linux/Mac启动脚本

echo "========================================"
echo "  NLP知识图谱自动化构建系统"
echo "========================================"
echo ""

# 检查Python
echo "[步骤检查]"
echo "1. 检查Python环境..."
if ! command -v python3 &> /dev/null; then
    echo "❌ Python3未安装"
    echo "请安装Python 3.8+"
    exit 1
fi
echo "✅ Python环境正常"

echo ""
echo "2. 检查Neo4j连接..."
echo "   请确保Neo4j已启动在 localhost:7687"
echo "   并在config.py中配置了正确的密码"
echo ""

# 确认执行
echo "[确认操作]"
echo "即将执行以下步骤："
echo "  1. 初始化目录结构"
echo "  2. 创建NLP语料库"
echo "  3. 提取实体和关系"
echo "  4. 构建知识图谱"
echo "  5. 生成1000+三元组"
echo ""
read -p "继续执行？(Y/N): " confirm
if [[ ! "$confirm" =~ ^[Yy]$ ]]; then
    echo "操作已取消"
    exit 0
fi

echo ""
echo "========================================"
echo "  开始构建知识图谱..."
echo "========================================"
echo ""

# 步骤1: 初始化
echo "[1/3] 初始化目录结构..."
python3 init_dirs.py
if [ $? -ne 0 ]; then
    echo "❌ 初始化失败"
    exit 1
fi

# 步骤2: 构建图谱
echo ""
echo "[2/3] 运行主程序（这可能需要几分钟）..."
python3 main.py
if [ $? -ne 0 ]; then
    echo "❌ 构建失败"
    echo "常见问题："
    echo "  - Neo4j未启动或密码错误"
    echo "  - 依赖包未安装（运行: pip3 install -r requirements.txt）"
    exit 1
fi

# 步骤3: 提示启动问答系统
echo ""
echo "[3/3] 准备启动问答系统..."
echo ""
echo "✅ 知识图谱构建完成！"
echo ""
echo "========================================"
echo "  后续操作"
echo "========================================"
echo ""
echo "1. 启动问答系统:"
echo "   python3 qa_system.py"
echo ""
echo "2. 打开Web界面:"
echo "   open index.html  (Mac)"
echo "   xdg-open index.html  (Linux)"
echo ""
echo "3. 查看Neo4j图谱:"
echo "   浏览器访问 http://localhost:7474"
echo ""
echo "========================================"
echo ""

read -p "是否现在启动问答系统？(Y/N): " start_qa
if [[ "$start_qa" =~ ^[Yy]$ ]]; then
    echo "正在启动问答系统..."
    python3 qa_system.py &
    sleep 2
    echo ""
    echo "✅ 问答系统已启动！"
    echo "   访问 http://localhost:8000/docs 查看API文档"
    echo ""
    
    # 尝试打开浏览器
    if command -v open &> /dev/null; then
        open index.html
    elif command -v xdg-open &> /dev/null; then
        xdg-open index.html
    fi
    echo "✅ 已尝试打开Web界面"
fi

echo ""
echo "========================================"
echo "  全部完成！"
echo "========================================"
echo ""
echo "项目文件位置: $(pwd)"
echo "运行日志: kg_build.log"
echo ""
