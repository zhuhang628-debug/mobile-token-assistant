
import json
import uuid
import argparse
import re
from pathlib import Path
from collections import defaultdict

import requests

# ==============================
# 1. 基础配置
# ==============================

BASE_DIR = Path(__file__).resolve().parent

DATASET_PATH = BASE_DIR / "evaluation_dataset_extended.json"
REPORT_PATH = BASE_DIR / "evaluation_report_extended.json"

DEFAULT_API_URL = "http://127.0.0.1:8000/api/chat"


# ==============================
# 2. 文本标准化
# ==============================

def normalize_text(text):
    text = str(text or "").lower()
    text = re.sub(r"\s+", "", text)
    text = text.replace(",", "").replace("，", "")
    text = re.sub(
        r"[。！？，、；：\"'“”‘’（）()\[\]【】<>《》]",
        "",
        text
    )
    return text


# ==============================
# 3. 调用聊天接口
# ==============================

def call_chat_api(api_url, question, thread_id):

    payload = {
        "question": question,
        "thread_id": thread_id
    }

    try:
        response = requests.post(
            api_url,
            json=payload,
            timeout=180
        )

        status_code = response.status_code

        try:
            data = response.json()
        except ValueError:
            return {
                "success": False,
                "answer": "",
                "thread_id": thread_id,
                "status_code": status_code,
                "error": "接口返回内容不是有效JSON",
                "raw_text": response.text[:2000]
            }

        if not response.ok:
            return {
                "success": False,
                "answer": data.get("answer", ""),
                "thread_id": data.get("thread_id", thread_id),
                "status_code": status_code,
                "error": data.get("detail", response.text[:1000]),
                "raw": data
            }

        return {
            "success": True,
            "answer": data.get("answer", ""),
            "thread_id": data.get("thread_id", thread_id),
            "recommendations": data.get("recommendations", []),
            "status_code": status_code,
            "error": None,
            "raw": data
        }

    except requests.RequestException as e:
        return {
            "success": False,
            "answer": "",
            "thread_id": thread_id,
            "status_code": None,
            "error": str(e)
        }


# ==============================
# 4. 加载测试数据
# ==============================

def load_dataset():

    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    items = dataset.get("questions", [])

    if not isinstance(items, list) or not items:
        raise ValueError("扩展测试集为空或格式错误")

    return dataset, items


# ==============================
# 5. 检查回答
# ==============================

def evaluate_answer(answer, expected_points, forbidden_claims=None):

    answer_normalized = normalize_text(answer)

    matched = []
    missed = []

    for index, alternatives in enumerate(expected_points or [], start=1):

        if isinstance(alternatives, str):
            alternatives = [alternatives]

        alternatives_normalized = [
            normalize_text(value)
            for value in alternatives
        ]

        hit = any(
            value and value in answer_normalized
            for value in alternatives_normalized
        )

        result = {
            "point": index,
            "alternatives": alternatives,
            "matched": hit
        }

        if hit:
            matched.append(result)
        else:
            missed.append(result)

    forbidden_found = []

    for claim in forbidden_claims or []:
        if normalize_text(claim) in answer_normalized:
            forbidden_found.append(claim)

    total = len(expected_points or [])

    hit_rate = len(matched) / total if total else 1.0

    return {
        "passed": not missed and not forbidden_found,
        "hit_rate": round(hit_rate, 4),
        "total_points": total,
        "matched_count": len(matched),
        "matched": matched,
        "missed": missed,
        "forbidden_found": forbidden_found
    }


# ==============================
# 6. 执行单道题目
# ==============================

def evaluate_single_item(item, api_url):

    thread_id = str(uuid.uuid4())
    turn_results = []

    turns = item.get("turns")

    if turns:
        questions = turns
    else:
        questions = [{
            "question": item.get("question", ""),
            "expected_points": item.get("expected_points", []),
            "forbidden_claims": item.get("forbidden_claims", [])
        }]

    for index, turn in enumerate(questions, start=1):

        question = turn.get("question", "")

        result = call_chat_api(
            api_url,
            question,
            thread_id
        )

        answer = result["answer"]

        check = evaluate_answer(
            answer,
            turn.get("expected_points", []),
            turn.get("forbidden_claims", [])
        )

        # 空输入属于特殊测试，单独记录，不要求必须返回某个固定HTTP状态
        if item.get("expect_http_error"):
            passed = (
                not result["success"]
                or result["status_code"] in [400, 422]
                or "请输入" in answer
                or "不能为空" in answer
                or "问题" in answer
            )
        else:
            passed = result["success"] and check["passed"]

        turn_results.append({
            "turn": index,
            "question": question,
            "actual_answer": answer,
            "status_code": result.get("status_code"),
            "success": result["success"],
            "passed": passed,
            "hit_rate": check["hit_rate"],
            "matched": check["matched"],
            "missed": check["missed"],
            "forbidden_found": check["forbidden_found"],
            "error": result.get("error"),
            "raw": result.get("raw")
        })

        if not result["success"]:
            break

    success = all(
        turn["success"]
        for turn in turn_results
    )

    passed = all(
        turn["passed"]
        for turn in turn_results
    )

    total_points = sum(
        len(turn.get("matched", [])) + len(turn.get("missed", []))
        for turn in turn_results
    )

    matched_count = sum(
        len(turn["matched"])
        for turn in turn_results
    )

    return {
        "id": item["id"],
        "category": item["category"],
        "question": item.get("question") or questions[0]["question"],
        "success": success,
        "passed": passed,
        "hit_rate": round(
            matched_count / total_points if total_points else 1.0,
            4
        ),
        "turn_results": turn_results
    }


# ==============================
# 7. 生成评测报告
# ==============================

def build_report(results, dataset_name):

    total = len(results)
    passed = sum(1 for item in results if item["passed"])

    api_failed = sum(
        1 for item in results
        if not item["success"]
    )

    statistics = defaultdict(lambda: {
        "total": 0,
        "passed": 0
    })

    for item in results:

        category = item["category"]
        statistics[category]["total"] += 1

        if item["passed"]:
            statistics[category]["passed"] += 1

    category_report = {}

    for category, stats in statistics.items():

        category_report[category] = {
            "total": stats["total"],
            "passed": stats["passed"],
            "failed": stats["total"] - stats["passed"],
            "accuracy": round(
                stats["passed"] / stats["total"], 4
            )
        }

    return {
        "dataset_name": dataset_name,
        "total": total,
        "passed": passed,
        "failed": total - passed,
        "api_failed": api_failed,
        "accuracy": round(passed / total, 4) if total else 0,
        "category_statistics": category_report,
        "details": results
    }


# ==============================
# 8. 主程序
# ==============================

def main():

    parser = argparse.ArgumentParser(
        description="移动Token智能导购助手扩展自动评测"
    )

    parser.add_argument(
        "--url",
        default=DEFAULT_API_URL
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None
    )

    args = parser.parse_args()

    if args.limit is not None and args.limit <= 0:
        parser.error("--limit必须大于0")

    dataset, items = load_dataset()

    if args.limit:
        items = items[:args.limit]

    print("=" * 60)
    print("移动Token智能导购助手扩展测试")
    print("测试题数：", len(items))
    print("API地址：", args.url)
    print("=" * 60)

    results = []

    for index, item in enumerate(items, start=1):

        print(
            f"\n[{index}/{len(items)}] "
            f"{item['id']} - {item['category']}"
        )

        result = evaluate_single_item(
            item,
            args.url
        )

        results.append(result)

        print("问题：", result["question"])
        print(
            "结果：",
            "PASS" if result["passed"] else "FAIL"
        )

        for turn in result["turn_results"]:

            print("  用户：", turn["question"])
            print("  AI：", turn["actual_answer"][:300])

            print(
                "  HTTP：",
                turn["status_code"]
            )

            if turn["missed"]:
                print("  缺失要点：", turn["missed"])

            if turn["error"]:
                print("  错误：", turn["error"])

    report = build_report(
        results,
        dataset.get("dataset_name", "扩展测试集")
    )

    with open(
        REPORT_PATH,
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            report,
            f,
            ensure_ascii=False,
            indent=2
        )

    print("\n" + "=" * 60)
    print("扩展测试完成")
    print("总题数：", report["total"])
    print("通过：", report["passed"])
    print("失败：", report["failed"])
    print("接口失败：", report["api_failed"])
    print(
        "通过率：",
        f"{report['accuracy'] * 100:.2f}%"
    )

    print("\n分类结果：")

    for category, stats in report["category_statistics"].items():

        print(
            f"{category}: "
            f"{stats['passed']}/{stats['total']} "
            f"通过"
        )

    print("\n报告位置：", REPORT_PATH)


if __name__ == "__main__":
    main()
