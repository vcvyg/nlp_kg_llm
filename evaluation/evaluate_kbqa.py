import os
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR / "benchmark_questions.csv"
RESULT_PATH = BASE_DIR / "metrics_result.csv"
FIG_PATH = BASE_DIR / "metrics_bar.png"

def parse_nodes(text):
    if pd.isna(text):
        return set()
    return set([x.strip() for x in str(text).split(";") if x.strip()])

def calc_metrics(gold, pred):
    tp = len(gold & pred)
    fp = len(pred - gold)
    fn = len(gold - pred)
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    exact_match = 1 if gold == pred else 0
    
    return tp, fp, fn, precision, recall, f1, exact_match

def main():
    print(f"Loading data from {DATA_PATH}...")
    df = pd.read_csv(DATA_PATH)
    
    rows = []
    total_tp = total_fp = total_fn = 0
    exact_count = 0
    
    for _, row in df.iterrows():
        qid = row["id"]
        question = row["question"]
        gold_nodes = parse_nodes(row["gold_nodes"])
        pred_nodes = parse_nodes(row["pred_nodes"])
        
        tp, fp, fn, p, r, f1, exact = calc_metrics(gold_nodes, pred_nodes)
        
        total_tp += tp
        total_fp += fp
        total_fn += fn
        exact_count += exact
        
        rows.append({
            "id": qid,
            "question": question,
            "gold_nodes": ";".join(gold_nodes),
            "pred_nodes": ";".join(pred_nodes),
            "TP": tp,
            "FP": fp,
            "FN": fn,
            "Precision": round(p, 4),
            "Recall": round(r, 4),
            "F1": round(f1, 4),
            "ExactMatch": exact
        })
        
    result_df = pd.DataFrame(rows)
    result_df.to_csv(RESULT_PATH, index=False, encoding="utf-8-sig")
    
    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    
    print("\n===== 知语助教 KBQA 评估结果 =====")
    print(f"Total Questions: {len(df)}")
    print(f"TP: {total_tp}")
    print(f"FP: {total_fp}")
    print(f"FN: {total_fn}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1:        {f1:.4f}")
    
    metrics = {
        "Precision": precision,
        "Recall": recall,
        "F1": f1
    }
    
    # 兼容各类中文字体
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS', 'sans-serif']
    plt.rcParams['axes.unicode_minus'] = False
    
    plt.figure(figsize=(7, 5))
    bars = plt.bar(metrics.keys(), metrics.values(), color=['#4c72b0', '#55a868', '#c44e52'])
    plt.ylim(0, 1.15)
    plt.title("KBQA 系统节点命中评估", fontsize=14, pad=15)
    plt.ylabel("Score")
    
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, yval + 0.02, f"{yval:.2f}", ha="center", va="bottom", fontsize=11)
        
    plt.tight_layout()
    plt.savefig(FIG_PATH, dpi=300)
    
    print(f"\n详细结果已保存：{RESULT_PATH}")
    print(f"指标图已保存：{FIG_PATH}")
    print("==================================\n")

if __name__ == "__main__":
    main()
