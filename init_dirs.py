"""
初始化项目目录结构
"""
import os

# 创建必要的目录
directories = ['web', 'data', 'corpus']

for directory in directories:
    os.makedirs(directory, exist_ok=True)
    print(f"✓ 创建目录: {directory}")

print("\n目录结构初始化完成！")
