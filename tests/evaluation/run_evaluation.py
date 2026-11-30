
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

DATASET_PATH = BASE_DIR / "evaluation_dataset.json"
REPORT_PATH = BASE_DIR / "evaluation_report.json"

DEFAULT_API_URL = "http://127.0.0.1:8000/api/chat"


# ==============================
# 2. 文本标准化
# ==============================

def normalize_text(text):
    """
    统一文本格式，减少标点、空格、数字分隔符造成的误判。
    例如：
    30,000,000 MT -> 30000000mt
    3000 万 MT -> 3000万mt
    """

    text = str(text or "").lower()

    # 去除空格
    text = re.sub(r"\s+", "", text)

    # 去除数字中的千位分隔符
    text = text.replace(",", "").replace("，", "")

    # 去除常见标点
    text = re.sub(
        r"[。！？，、；：\"'“”‘’（）()\[\]【】<>《》]",
        "",
        text
    )

    return text


# ==============================
# 3. 调用 FastAPI 接口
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

        response.raise_for_status()

        data = response.json()

        return {
            "success": True,
            "answer": data.get("answer", ""),
            "thread_id": data.get("thread_id", thread_id),
            "recommendations": data.get("recommendations", []),
            "raw": data
        }

    except requests.RequestException as e:

        return {
            "success": False,
            "answer": "",
            "thread_id": thread_id,
            "recommendations": [],
            "error": str(e)
        }

    except ValueError as e:

        return {
            "success": False,
            "answer": "",
            "thread_id": thread_id,
            "recommendations": [],
            "error": f"接口返回内容不是有效JSON：{e}"
        }


# ==============================
# 4. 加载官方22题评测集
# ==============================

def load_dataset():

    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    # 兼容新版 questions 和旧版 items
    items = dataset.get("questions")

    if items is None:
        items = dataset.get("items", [])

    if not isinstance(items, list):
        raise ValueError("评测集格式错误：questions/items 必须是列表")

    if not items:
        raise ValueError("评测集为空，请检查 evaluation_dataset.json")

    return items


# ==============================
# 5. 检查答案要点
# ==============================

def evaluate_answer(answer, expected_points, forbidden_claims=None):
    """
    expected_points 是分组结构：
    [
        ["学霸计划"],
        ["59元", "59 元"],
        ["3000万", "30,000,000"]
    ]

    每组代表一个考查要点。
    组内任意一个表达出现，就认为该要点命中。
    """

    answer_normalized = normalize_text(answer)

    expected_points = expected_points or []
    forbidden_claims = forbidden_claims or []

    matched = []
    missed = []

    for index, alternatives in enumerate(expected_points, start=1):

        # 兼容单个字符串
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

        point_result = {
            "point": index,
            "alternatives": alternatives,
            "matched": hit
        }

        if hit:
            matched.append(point_result)
        else:
            missed.append(point_result)

    forbidden_found = []

    for claim in forbidden_claims:

        claim_normalized = normalize_text(claim)

        if claim_normalized and claim_normalized in answer_normalized:
            forbidden_found.append(claim)

    total = len(expected_points)

    hit_rate = (
        len(matched) / total
        if total
        else 1.0
    )

    passed = (
        len(missed) == 0
        and len(forbidden_found) == 0
    )

    return {
        "passed": passed,
        "hit_rate": round(hit_rate, 4),
        "total_points": total,
        "matched_count": len(matched),
        "matched": matched,
        "missed": missed,
        "forbidden_found": forbidden_found
    }


# ==============================
# 6. 执行单道评测题
# ==============================

def evaluate_single_item(item, api_url):

    thread_id = str(uuid.uuid4())

    turns = item.get("turns")

    turn_results = []

    # --------------------------
    # 多轮对话
    # --------------------------

    if turns:

        for index, turn in enumerate(turns, start=1):

            question = turn.get("question") or turn.get("user")

            if not question:
                raise ValueError(
                    f"{item['id']} 第{index}轮缺少 question 字段"
                )

            result = call_chat_api(
                api_url=api_url,
                question=question,
                thread_id=thread_id
            )

            answer = result["answer"]

            check = evaluate_answer(
                answer=answer,
                expected_points=turn.get("expected_points", []),
                forbidden_claims=turn.get("forbidden_claims", [])
            )

            turn_results.append({
                "turn": index,
                "question": question,
                "expected_points": turn.get("expected_points", []),
                "actual_answer": answer,
                "success": result["success"],
                "passed": result["success"] and check["passed"],
                "hit_rate": check["hit_rate"],
                "matched": check["matched"],
                "missed": check["missed"],
                "forbidden_found": check["forbidden_found"],
                "error": result.get("error")
            })

            if not result["success"]:
                break

    # --------------------------
    # 单轮问答
    # --------------------------

    else:

        question = item.get("question", "")

        result = call_chat_api(
            api_url=api_url,
            question=question,
            thread_id=thread_id
        )

        answer = result["answer"]

        check = evaluate_answer(
            answer=answer,
            expected_points=item.get("expected_points", []),
            forbidden_claims=item.get("forbidden_claims", [])
        )

        turn_results.append({
            "turn": 1,
            "question": question,
            "expected_points": item.get("expected_points", []),
            "actual_answer": answer,
            "success": result["success"],
            "passed": result["success"] and check["passed"],
            "hit_rate": check["hit_rate"],
            "matched": check["matched"],
            "missed": check["missed"],
            "forbidden_found": check["forbidden_found"],
            "error": result.get("error")
        })

    # --------------------------
    # 汇总单题结果
    # --------------------------

    success = all(
        turn["success"]
        for turn in turn_results
    )

    total_points = sum(
        len(turn["expected_points"])
        for turn in turn_results
    )

    matched_count = sum(
        len(turn["matched"])
        for turn in turn_results
    )

    hit_rate = (
        matched_count / total_points
        if total_points
        else 1.0
    )

    passed = (
        success
        and all(turn["passed"] for turn in turn_results)
    )

    missed = [
        {
            "turn": turn["turn"],
            "points": turn["missed"]
        }
        for turn in turn_results
        if turn["missed"]
    ]

    forbidden_found = [
        {
            "turn": turn["turn"],
            "claims": turn["forbidden_found"]
        }
        for turn in turn_results
        if turn["forbidden_found"]
    ]

    return {
        "id": item["id"],
        "category": item["category"],
        "question": item.get("question") or turns[0]["question"],
        "success": success,
        "passed": passed,
        "hit_rate": round(hit_rate, 4),
        "matched_count": matched_count,
        "total_points": total_points,
        "missed": missed,
        "forbidden_found": forbidden_found,
        "turn_results": turn_results
    }


# ==============================
# 7. 汇总评测报告
# ==============================

def build_report(results):

    total = len(results)

    passed = sum(
        1 for item in results
        if item["passed"]
    )

    api_failed = sum(
        1 for item in results
        if not item["success"]
    )

    category_stats = defaultdict(
        lambda: {
            "total": 0,
            "passed": 0,
            "hit_rate_sum": 0
        }
    )

    for item in results:

        category = item["category"]

        stats = category_stats[category]

        stats["total"] += 1

        if item["passed"]:
            stats["passed"] += 1

        stats["hit_rate_sum"] += item["hit_rate"]

    category_report = {}

    for category, stats in category_stats.items():

        category_report[category] = {
            "total": stats["total"],
            "passed": stats["passed"],
            "failed": stats["total"] - stats["passed"],
            "accuracy": round(
                stats["passed"] / stats["total"],
                4
            ),
            "average_hit_rate": round(
                stats["hit_rate_sum"] / stats["total"],
                4
            )
        }

    return {
        "dataset_name": "移动Token智能导购助手官方22题评测集",
        "total": total,
        "passed": passed,
        "failed": total - passed,
        "api_failed": api_failed,
        "accuracy": round(
            passed / total,
            4
        ) if total else 0,
        "category_statistics": category_report,
        "details": results
    }


# ==============================
# 8. 主程序
# ==============================

def main():

    parser = argparse.ArgumentParser(
        description="移动Token智能导购助手官方22题自动评测"
    )

    parser.add_argument(
        "--url",
        default=DEFAULT_API_URL,
        help="FastAPI聊天接口地址"
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="限制评测题数，例如 --limit 5"
    )

    args = parser.parse_args()

    if args.limit is not None and args.limit <= 0:
        parser.error("--limit 必须是大于0的整数")

    items = load_dataset()

    total_items = len(items)

    if args.limit is not None:
        items = items[:args.limit]

    if args.limit is not None:
        report_path = BASE_DIR / f"evaluation_report_{len(items)}.json"
    else:
        report_path = REPORT_PATH

    print("=" * 55)
    print("移动Token智能导购助手官方样例自动评测")
    print("评测集总题数：", total_items)
    print("本次评测题数：", len(items))
    print("接口地址：", args.url)
    print("=" * 55)

    results = []

    for index, item in enumerate(items, start=1):

        print(
            f"\n[{index}/{len(items)}] "
            f"正在测试第{item['id']}题："
            f"{item['category']}"
        )

        result = evaluate_single_item(
            item=item,
            api_url=args.url
        )

        results.append(result)

        status = "通过" if result["passed"] else "未通过"

        print("测试结果：", status)

        print(
            "答案要点命中率：",
            f"{result['hit_rate'] * 100:.1f}%"
        )

        if result["missed"]:
            print("缺失要点：", result["missed"])

        if result["forbidden_found"]:
            print("疑似违规内容：", result["forbidden_found"])

        if not result["success"]:
            for turn in result["turn_results"]:
                if turn.get("error"):
                    print("接口错误：", turn["error"])

    report = build_report(results)

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            report,
            f,
            ensure_ascii=False,
            indent=2
        )

    print("\n" + "=" * 55)
    print("评测完成")
    print("总题数：", report["total"])
    print("通过：", report["passed"])
    print("未通过：", report["failed"])
    print("接口失败：", report["api_failed"])
    print("整体通过率：", f"{report['accuracy'] * 100:.1f}%")

    print("\n各类型测试结果：")

    for category, stats in report["category_statistics"].items():

        print(
            f"{category}: "
            f"{stats['passed']}/{stats['total']} "
            f"通过，"
            f"通过率 {stats['accuracy'] * 100:.1f}%"
        )

    print("\n报告保存位置：", report_path)


if __name__ == "__main__":
    main()
