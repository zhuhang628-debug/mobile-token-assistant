"""会话参数状态管理：只允许本轮明确更新的字段覆盖历史值。"""
from __future__ import annotations
import re
from typing import Any

PROFILE_FIELDS = (
    "age", "budget", "package_price", "package_type", "model",
    "input_tokens", "monthly_mt", "user_type", "usage_scenario",
)

CLEAR_TERMS = {
    "age": ("年龄", "岁数"),
    "budget": ("预算",),
    "package_price": ("套餐价格", "价格"),
    "package_type": ("套餐类型", "套餐"),
    "model": ("模型",),
    "input_tokens": ("输入token", "token数量"),
    "monthly_mt": ("月度mt", "mt额度"),
    "user_type": ("身份", "学生身份", "创作者身份", "开发者身份"),
    "usage_scenario": ("使用场景", "用途", "使用目的"),
}

CLEAR_VERBS = ("清除", "清空", "取消", "删除", "去掉", "不再考虑", "不考虑", "不需要", "忽略")

def explicit_clear(question: str, field: str) -> bool:
    text = re.sub(r"\s+", "", (question or "")).lower()
    return any(v in text for v in CLEAR_VERBS) and any(
        term in text for term in CLEAR_TERMS.get(field, ())
    )

def extract_budget(question: str) -> int | None:
    text = (question or "").replace(",", "").replace("，", "")
    # 防止将年龄变化语句里的数字识别成预算
    if re.search(r"(年龄|岁数).{0,6}(改成|调整为|改为|变为|是).{0,4}\d+", text):
        return None
    patterns = (
        r"(?:预算中的|预算中|预算里|每月预算|月预算|预算)(?:提高到|增加到|调整到|调整为|改成|指|是|为)?\s*(\d+(?:\.\d+)?)\s*(?:元|块钱|块)?",
        r"(?:提高预算到|提高到|增加到|调整到|改成)\s*(\d+(?:\.\d+)?)\s*(?:元|块钱|块)?",
    )
    for pattern in patterns:
        m = re.search(pattern, text)
        if m:
            value = float(m.group(1))
            return int(value) if value >= 0 and value.is_integer() else None
    return None

def extract_age(question: str) -> int | None:
    text = (question or "").strip()
    patterns = (
        r"(?:年龄改成|年龄调整为|年龄改为|年龄是?|我今年|今年|现年)\s*(\d{1,3})\s*(?:周岁|岁)",
        r"(\d{1,3})\s*周岁",
        r"(\d{1,3})\s*岁",
    )
    for pattern in patterns:
        m = re.search(pattern, text)
        if m:
            age = int(m.group(1))
            return age if 1 <= age <= 120 else None
    return None

def explicit_user_type(question: str) -> str | None:
    text = re.sub(r"\s+", "", (question or "")).lower()
    if any(x in text for x in ("不考虑", "不再考虑", "取消", "清除", "清空", "不需要", "忽略")):
        return None
    groups = {
        "student": ("我是大学生", "我是高校学生", "我是学生", "在校大学生", "在校生", "大学生", "大一学生", "大二学生", "大三学生", "大四学生", "本科生", "研究生", "高校在读"),
        "creator": ("我是内容创作者", "我是创作者", "我是up主", "我是自媒体", "mcn签约"),
        "developer": ("我是开发者", "我是程序员", "我做开发"),
        "teacher": ("我是教师", "我是老师"),
        "general": ("我是普通用户", "普通用户", "普通个人用户", "非学生用户"),
    }
    for kind, phrases in groups.items():
        if any(p in text for p in phrases):
            return kind
    return None

def merge_profile(previous: dict[str, Any], extracted: dict[str, Any], question: str) -> dict[str, Any]:
    """本轮明确值覆盖旧值；未提及字段继承；显式清除才清空。"""
    merged = {field: previous.get(field) for field in PROFILE_FIELDS}
    updated = set(extracted.get("updated_fields") or [])
    for field in PROFILE_FIELDS:
        value = extracted.get(field)
        if value is not None:
            merged[field] = value
            updated.add(field)
        elif explicit_clear(question, field):
            merged[field] = None
            updated.add(field)

    # 数字语义确定性兜底：货币预算与年龄严格分开
    budget = extract_budget(question)
    age = extract_age(question)
    if budget is not None:
        merged["budget"] = budget
        updated.add("budget")
        # 用户明确说明“100元不是年龄”时，不触碰历史年龄
    if age is not None:
        merged["age"] = age
        updated.add("age")

    kind = explicit_user_type(question)
    if kind:
        merged["user_type"] = kind
        updated.add("user_type")

    # 处理明确取消身份的情形
    if explicit_clear(question, "user_type"):
        merged["user_type"] = "general"
        updated.add("user_type")

    return {"profile": merged, "updated_fields": sorted(updated)}
