@echo off
chcp 65001 >nul
echo ========================================
echo   NLP知识图谱自动化构建系统
echo ========================================
echo.

echo [步骤检查]
echo 1. 检查Python环境...
python --version >nul 2>&1
if errorlevel 1 (
    echo ❌ Python未安装或未添加到PATH
    echo 请安装Python 3.8+
    pause
    exit /b 1
)
echo ✅ Python环境正常

echo.
echo 2. 检查Neo4j连接...
echo    请确保Neo4j已启动在 localhost:7687
echo    并在config.py中配置了正确的密码
echo.

echo [确认操作]
echo 即将执行以下步骤：
echo   1. 初始化目录结构
echo   2. 创建NLP语料库
echo   3. 提取实体和关系
echo   4. 构建知识图谱
echo   5. 生成1000+三元组
echo.
set /p confirm="继续执行？(Y/N): "
if /i not "%confirm%"=="Y" (
    echo 操作已取消
    pause
    exit /b 0
)

echo.
echo ========================================
echo   开始构建知识图谱...
echo ========================================
echo.

REM 步骤1: 初始化目录
echo [1/3] 初始化目录结构...
python init_dirs.py
if errorlevel 1 (
    echo ❌ 初始化失败
    pause
    exit /b 1
)

REM 步骤2: 构建知识图谱
echo.
echo [2/3] 运行主程序（这可能需要几分钟）...
python main.py
if errorlevel 1 (
    echo ❌ 构建失败，请查看错误信息
    echo 常见问题：
    echo   - Neo4j未启动或密码错误
    echo   - 依赖包未安装（运行: pip install -r requirements.txt）
    pause
    exit /b 1
)

REM 步骤3: 启动问答系统（在新窗口）
echo.
echo [3/3] 准备启动问答系统...
echo.
echo ✅ 知识图谱构建完成！
echo.
echo ========================================
echo   后续操作
echo ========================================
echo.
echo 1. 启动问答系统（将打开新窗口）:
echo    start python qa_system.py
echo.
echo 2. 打开Web界面:
echo    start index.html
echo.
echo 3. 查看Neo4j图谱:
echo    浏览器访问 http://localhost:7474
echo.
echo ========================================
echo.

set /p start_qa="是否现在启动问答系统？(Y/N): "
if /i "%start_qa%"=="Y" (
    echo 正在启动问答系统...
    start "NLP问答系统" cmd /k python qa_system.py
    timeout /t 3 >nul
    echo.
    echo ✅ 问答系统已启动！
    echo    访问 http://localhost:8000/docs 查看API文档
    echo.
    start index.html
    echo ✅ 已打开Web界面
)

echo.
echo ========================================
echo   全部完成！
echo ========================================
echo.
echo 项目文件位置: %cd%
echo 运行日志: kg_build.log
echo.
pause
