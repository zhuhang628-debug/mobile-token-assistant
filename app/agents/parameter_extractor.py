
import json
import re
from typing import Any

from app.core.moma_client import chat


# ============================================================
# 1. 允许的意图和参数
# ============================================================

ALLOWED_INTENTS = {
    "recommend",
    "package_query",
    "estimate",
    "rule",
    "qa",
    "clarify",
}

ALLOWED_FIELDS = {
    "age",
    "budget",
    "package_price",
    "package_type",
    "model",
    "input_tokens",
    "monthly_mt",
    "user_type",
    "usage_scenario",
}

PACKAGE_TYPES = {
    "student",
    "creator",
    "monthly",
    "one_time",
}

USER_TYPES = {
    "student",
    "creator",
    "developer",
    "teacher",
    "general",
}


# ============================================================
# 2. 参数提取提示词
# ============================================================

SYSTEM_PROMPT = """
你是移动Token智能导购助手的参数提取模块。
你的任务是从用户当前问题和必要的对话历史中提取结构化参数。

你只能输出一个合法JSON对象，不要输出Markdown代码块，不要输出解释文字。

一、输出格式

{
    "intent": "recommend",
    "age": null,
    "budget": null,
    "package_price": null,
    "package_type": null,
    "model": null,
    "input_tokens": null,
    "monthly_mt": null,
    "user_type": null,
    "usage_scenario": null,
    "updated_fields": [],
    "need_clarification": false,
    "clarification_question": null
}

二、意图识别

intent只能是以下值：

1. recommend：用户希望根据自身情况推荐套餐。
2. package_query：用户询问某个具体价格、类型的套餐包含多少MT或有什么权益。
3. estimate：用户希望估算AI模型调用的Token或MT消耗。
4. rule：用户询问套餐办理、兑换、清零、使用限制等规则。
5. qa：用户询问移动Token、MT、应用、API Key等一般知识。
6. clarify：当前信息不足以判断用户具体想做什么，需要澄清。

三、参数提取规则

1. age：用户明确表达的年龄，必须是整数。
2. budget：用户用于选择套餐的预算，例如“预算100元”。
3. package_price：用户正在查询的具体套餐价格，例如“79元套餐有多少MT”。
4. package_type：套餐类型，只能是：
   - student：学霸计划
   - creator：达人计划
   - monthly：月包
   - one_time：次包
5. model：用户明确提到的模型名称。
6. input_tokens：用户提供的输入Token数量，必须是非负整数。
7. monthly_mt：用户当前拥有的月度MT数量，必须是非负整数。
8. user_type：用户明确表达的身份，只能是：
   - student：学生
   - creator：创作者
   - developer：开发者
   - teacher：教师
   - general：普通用户
9. usage_scenario：用户明确表达的使用目的，例如学习、编程、办公、视频剪辑、图片生成等。

四、身份和使用场景必须区分

1. 只有用户明确表达身份时，才更新user_type。
2. 用户说“我想用AI学习编程”，只能提取usage_scenario，不得推断为student或developer。
3. 用户说“我是大学生”，可以提取user_type=student。
4. 用户说“我是程序员”，可以提取user_type=developer。
5. 用户没有明确身份时，user_type保持null。
6. 不得因为用户没有说明身份，就自动设置user_type=general。
7. 只有用户明确说“我是普通用户”等表达时，才设置user_type=general。

五、budget和package_price必须区分

1. “预算100元，推荐套餐”：
   budget=100，package_price=null，intent=recommend。
2. “79元套餐有多少MT”：
   package_price=79，budget=null，intent=package_query。
3. “我预算100元，想看看学霸计划”：
   budget=100，package_type=student，intent=recommend。
4. 不得把查询价格误识别为预算。


六、多轮对话规则

1. 优先识别用户当前问题中明确新增或修改的参数。
2. 不要把历史参数复制到本轮提取结果中。
3. 如果用户当前说“预算改成200元”，只更新budget。
4. 如果用户当前说“我今年25岁”，更新age。
5. 如果用户明确说“不考虑学生身份了”或“清除年龄”，对应字段应设置为null，并加入updated_fields。
6. 如果用户只说“那就推荐这个”，应结合历史理解意图，但不能凭空修改参数。
7. updated_fields必须包含本轮实际新增、修改或清除的字段。
8. 不能因为某个参数没有出现在当前问题中，就把它加入updated_fields。
9. 如果上一轮助手提出了明确问题，当前用户是在回答该问题，应优先延续上一轮的业务意图。
10. 例如：上一轮助手询问年龄，用户回答“22岁”，应提取age=22，并延续上一轮的recommend意图。
11. 例如：上一轮助手询问套餐类型，用户回答“学霸计划”，应延续上一轮的package_query意图。
12. 不得因为当前回答较短，就将其自动识别为普通知识问答。

七、澄清规则

1. 套餐推荐没有预算时，不需要追问预算，可以先推荐符合资格的套餐。
2. 学霸计划推荐涉及年龄资格；如果用户没有提供年龄，且需要判断是否符合资格，可以询问年龄。
3. 用户查询具体套餐，但价格或套餐类型不明确，且无法唯一确定时，可以追问。
4. 用户估算MT消耗时，如果缺少模型或Token数量等必要信息，可以追问。
5. 普通知识问答、规则问答不应无故追问预算、年龄或身份。
6. 只有确实无法继续处理时，need_clarification才设为true。

八、输出要求

1. 未提取到的字段使用null。
2. updated_fields必须是数组，只能包含允许的字段名。
3. 不得编造用户没有提供的年龄、预算、价格、模型或Token数量。
4. intent必须使用规定值。
5. need_clarification必须是布尔值。
6. clarification_question没有追问时使用null。
"""


# ============================================================
# 3. 解析模型返回的JSON
# ============================================================

def parse_json_result(result: Any) -> dict:
    """
    将MoMA返回内容解析为Python字典。
    兼容字符串、字典以及常见的模型响应对象。
    """

    if isinstance(result, dict):
        data = result

    elif isinstance(result, str):
        content = result.strip()

        # 去掉可能存在的Markdown代码块标记
        content = re.sub(
            r"^```(?:json)?\s*|\s*```$",
            "",
            content,
            flags=re.IGNORECASE
        ).strip()

        # 优先直接解析
        try:
            data = json.loads(content)
        except json.JSONDecodeError:
            # 如果前后存在额外文字，尝试提取第一个JSON对象
            match = re.search(r"\{[\s\S]*\}", content)

            if not match:
                raise ValueError("模型没有返回有效的JSON对象")

            data = json.loads(match.group())

    else:
        # 兼容部分SDK返回对象
        content = getattr(result, "content", None)

        if content is None:
            raise TypeError(
                f"不支持的模型返回类型：{type(result).__name__}"
            )

        return parse_json_result(content)

    if not isinstance(data, dict):
        raise ValueError("模型返回的JSON必须是对象")

    return data


# ============================================================
# 4. 数值校验
# ============================================================

def validate_number(
    value: Any,
    field_name: str,
    allow_zero: bool = True,
) -> int | None:
    """
    校验数值字段。
    拒绝布尔值、小数、负数和无法转换的内容。
    """

    if value is None:
        return None

    # Python中bool是int的子类，需要单独排除
    if isinstance(value, bool):
        raise ValueError(f"{field_name}不能是布尔值")

    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{field_name}必须是数字")

    if not number.is_integer():
        raise ValueError(f"{field_name}必须是整数")

    number = int(number)

    if number < 0:
        raise ValueError(f"{field_name}不能小于0")

    if not allow_zero and number == 0:
        raise ValueError(f"{field_name}必须大于0")

    return number


# ============================================================
# 5. 校验和规范化提取结果
# ============================================================

def validate_parameters(data: dict) -> dict:
    """
    校验模型提取结果，并统一返回字段结构。
    """

    if not isinstance(data, dict):
        raise ValueError("参数提取结果必须是字典")

    intent = data.get("intent")

    if intent not in ALLOWED_INTENTS:
        intent = "clarify"

    result = {
        "intent": intent,
        "age": validate_number(
            data.get("age"),
            "age",
            allow_zero=False
        ),
        "budget": validate_number(
            data.get("budget"),
            "budget"
        ),
        "package_price": validate_number(
            data.get("package_price"),
            "package_price",
            allow_zero=False
        ),
        "package_type": data.get("package_type"),
        "model": data.get("model"),
        "input_tokens": validate_number(
            data.get("input_tokens"),
            "input_tokens"
        ),
        "monthly_mt": validate_number(
            data.get("monthly_mt"),
            "monthly_mt"
        ),
        "user_type": data.get("user_type"),
        "usage_scenario": data.get("usage_scenario"),
        "updated_fields": [],
        "need_clarification": data.get(
            "need_clarification",
            False
        ),
        "clarification_question": data.get(
            "clarification_question"
        ),
    }

    # 年龄范围基础校验
    if result["age"] is not None and not 1 <= result["age"] <= 120:
        raise ValueError("age必须在1到120之间")

    # 套餐类型校验
    if (
        result["package_type"] is not None
        and result["package_type"] not in PACKAGE_TYPES
    ):
        raise ValueError("package_type不在允许范围内")

    # 用户身份校验
    if (
        result["user_type"] is not None
        and result["user_type"] not in USER_TYPES
    ):
        raise ValueError("user_type不在允许范围内")

    # 文本字段校验
    for field in ("model", "usage_scenario"):
        value = result[field]

        if value is not None:
            if not isinstance(value, str):
                raise ValueError(f"{field}必须是字符串")

            value = value.strip()

            if not value:
                value = None

            if value is not None and len(value) > 100:
                raise ValueError(f"{field}长度不能超过100")

            result[field] = value

    # updated_fields校验
    updated_fields = data.get("updated_fields", [])

    if not isinstance(updated_fields, list):
        raise ValueError("updated_fields必须是数组")

    normalized_fields = []

    for field in updated_fields:
        if field not in ALLOWED_FIELDS:
            continue

        if field not in normalized_fields:
            normalized_fields.append(field)

    result["updated_fields"] = normalized_fields

    # 澄清字段校验
    if not isinstance(result["need_clarification"], bool):
        result["need_clarification"] = False

    question = result["clarification_question"]

    if question is not None:
        if not isinstance(question, str):
            question = None
        else:
            question = question.strip() or None

    result["clarification_question"] = question

    return result


# ============================================================
# 6. 模型调用失败时的安全返回
# ============================================================

def build_fallback_result(message: str) -> dict:
    """
    当模型调用或JSON解析失败时，返回统一结构，
    避免异常直接传递到FastAPI。
    """

    return {
        "intent": "clarify",
        "age": None,
        "budget": None,
        "package_price": None,
        "package_type": None,
        "model": None,
        "input_tokens": None,
        "monthly_mt": None,
        "user_type": None,
        "usage_scenario": None,
        "updated_fields": [],
        "need_clarification": True,
        "clarification_question": message,
    }


def _assistant_recently_asked_age(history: list | None) -> bool:
    """判断最近一条有效助手消息是否明确在询问年龄。"""
    if not isinstance(history, list):
        return False
    for item in reversed(history):
        if not isinstance(item, dict) or item.get("role") != "assistant":
            continue
        content = item.get("content")
        if not isinstance(content, str):
            continue
        return bool(re.search(
            r"(多大|几岁|年龄|今年.{0,4}岁|补充.{0,4}年龄|确认.{0,4}年龄)",
            content.strip()
        ))
    return False


def _has_explicit_age_evidence(question: str, history: list | None) -> bool:
    """年龄需有语义证据；货币金额不得作为年龄，裸数字仅在回答年龄追问时放行。"""
    text = (question or "").strip()
    if not text:
        return False
    if re.search(r"\d+(?:\.\d+)?\s*(?:元|块钱|块)", text):
        return bool(re.search(
            r"(?:年龄|今年|我今年|现年)\s*\d{1,3}\s*岁|\d{1,3}\s*岁",
            text
        ))
    if re.search(
        r"\d{1,3}\s*(?:岁|周岁)|(?:年龄|今年|我今年|现年|已经)\s*\d{1,3}",
        text
    ):
        return True
    if re.fullmatch(r"\s*\d{1,3}\s*", text):
        return _assistant_recently_asked_age(history)
    return False


def _extract_explicit_budget(question: str) -> int | None:
    """从明确预算表达中提取金额，作为模型提取结果的确定性兜底。"""
    text = (question or "").strip()
    patterns = [
        # 明确预算语义后允许省略“元”：预算提高到100、预算改成100元
        r"(?:预算中的|预算里|预算为|预算是|每月预算|月预算|预算)(?:提高到|增加到|调整到|调整为|改成|指|是)?\s*(\d+(?:\.\d+)?)\s*(?:元|块钱|块)?",
        r"(?:提高预算到|控制在)\s*(\d+(?:\.\d+)?)\s*(?:元|块钱|块)?",
        r"(\d+(?:\.\d+)?)\s*(?:元|块钱|块)\s*(?:预算|以内|左右)",
    ]
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            value = float(match.group(1))
            if value.is_integer() and value >= 0:
                return int(value)
    return None



def _extract_explicit_age(question: str) -> int | None:
    """只从明确的年龄表达中提取年龄，不把普通数字当成年龄。"""
    text = (question or "").strip()
    patterns = [
        r"(?:年龄改成|年龄调整为|年龄改为|年龄是?|改成|调整为|我今年|今年|现年|我)\s*(?:是)?\s*(\d{1,3})\s*(?:周岁|岁)",
        r"(\d{1,3})\s*周岁",
    ]
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            age = int(match.group(1))
            if 1 <= age <= 120:
                return age
    return None


def _extract_explicit_user_type(question: str) -> str | None:
    """提取本轮明确声明的用户身份。"""
    text = re.sub(r"\s+", "", (question or "")).lower()
    if any(word in text for word in ["我是大学生", "我是高校学生", "我是学生", "在校大学生", "在校生", "大学生", "大一学生", "大二学生", "大三学生", "大四学生", "本科生", "研究生", "高校在读"]):
        return "student"
    if any(word in text for word in ["我是普通用户", "普通用户", "普通个人用户", "非学生用户"]):
        return "general"
    if any(word in text for word in ["我是创作者", "我是内容创作者", "我是up主", "我是自媒体"]):
        return "creator"
    if any(word in text for word in ["我是开发者", "我是程序员"]):
        return "developer"
    if any(word in text for word in ["我是老师", "我是教师"]):
        return "teacher"
    return None



def _extract_model_name(question: str) -> str | None:
    matches = re.findall(r"DeepSeek[- ]?V[0-9.]+[- ]?Flash|GLM[- ]?[0-9.]+", question, re.IGNORECASE)
    return ",".join(matches) if matches else None


def _extract_input_tokens(question: str) -> int | None:
    match = re.search(r"([0-9,.]+)\s*(万|亿)?\s*(?:个)?\s*(?:输入)?\s*token", question, re.IGNORECASE)
    if not match:
        return None
    value = float(match.group(1).replace(",", ""))
    multiplier = {"万": 10_000, "亿": 100_000_000}.get(match.group(2), 1)
    return int(value * multiplier)


def _extract_monthly_mt(question: str) -> int | None:
    match = re.search(r"(?:月度额度|月度MT|MT额度)(?:为|是|=)?\s*([0-9,]+)", question, re.IGNORECASE)
    if not match:
        return None
    try:
        return int(match.group(1).replace(",", ""))
    except ValueError:
        return None

def _deterministic_profile_result(question: str, history: list | None = None) -> dict | None:
    """
    对身份、预算、年龄均有明确表达的套餐推荐画像直接结构化。
    这类输入无需调用LLM，避免模型接口或JSON格式异常导致整句识别失败。
    """
    user_type = _extract_explicit_user_type(question)
    budget = _extract_explicit_budget(question)
    age = _extract_explicit_age(question)

    previous_recommendation = False
    if isinstance(history, list):
        previous_recommendation = any(
            isinstance(item, dict)
            and item.get("role") == "assistant"
            and any(k in str(item.get("content", "")) for k in ["套餐", "推荐", "学霸计划"])
            for item in history[-4:]
        )

    # 明确身份+预算即可进入推荐；年龄缺失时由推荐节点按规则追问。
    has_profile = user_type is not None and budget is not None
    # 预算单独出现且明确在询问套餐时，也走推荐流程，避免依赖MoMA识别。
    # 身份未知时由推荐节点给出条件式说明并追问，不擅自认定学生身份。
    has_budget_only_request = (
        budget is not None
        and any(word in question for word in ["推荐", "套餐", "有什么", "怎么选"])
    )
    has_partial_profile = previous_recommendation and any(
        value is not None for value in (user_type, budget, age)
    )
    asks_student_plan_eligibility = (
        "学霸计划" in question
        and any(word in question for word in ["能办理", "可以办理", "能不能", "可以吗", "符合资格", "办理资格"])
        and (age is not None or user_type == "general")
    )

    if not (
        has_profile
        or has_budget_only_request
        or has_partial_profile
        or asks_student_plan_eligibility
    ):
        return None

    updated_fields = [
        field for field, value in (
            ("age", age),
            ("budget", budget),
            ("user_type", user_type),
        )
        if value is not None
    ]

    return {
        "intent": "recommend",
        "age": age,
        "budget": budget,
        "package_price": None,
        "package_type": "student" if user_type == "student" else None,
        "model": None,
        "input_tokens": None,
        "monthly_mt": None,
        "user_type": user_type,
        "usage_scenario": None,
        "updated_fields": updated_fields,
        "need_clarification": False,
        "clarification_question": None,
    }


# ============================================================
# 7. 提取用户参数
# ============================================================

def extract_parameters(
    question: str,
    history: list | None = None,
) -> dict:
    """
    调用MoMA提取用户意图和参数。

    question：用户当前问题
    history：此前的对话历史

    注意：
    返回值只包含本轮提取结果。
    历史参数的保留和合并由workflow负责。
    """

    if not isinstance(question, str) or not question.strip():
        return build_fallback_result("请先告诉我你想咨询什么内容。")

    # 对明确的学生身份+预算+年龄画像走确定性提取，不依赖MoMA可用性。
    deterministic_result = _deterministic_profile_result(question, history)
    if deterministic_result is not None:
        return deterministic_result

    # 手册已有确定答案的知识问答直接走 QA，不再调用 MoMA 做无关参数抽取。
    # 这样可避免模型空响应/意图漂移导致明确问题被误判为 clarify 或 package_query。
    from app.agents.intent_router import deterministic_knowledge_answer
    if deterministic_knowledge_answer(question) is not None:
        return {
            "intent": "qa", "age": None, "budget": None,
            "package_price": None, "package_type": None, "model": None,
            "input_tokens": None, "monthly_mt": None, "user_type": None,
            "usage_scenario": None, "updated_fields": [],
            "need_clarification": False, "clarification_question": None,
        }

    models = _extract_model_name(question)
    input_tokens = _extract_input_tokens(question)
    normalized_estimate = re.sub(r"\s+", "", question).lower()
    if models and input_tokens is not None and any(word in normalized_estimate for word in ["多少mt", "约扣", "消耗", "估算"]):
        return {
            "intent": "estimate", "age": None, "budget": None,
            "package_price": None, "package_type": None, "model": models,
            "input_tokens": input_tokens, "monthly_mt": _extract_monthly_mt(question),
            "user_type": None, "usage_scenario": None,
            "updated_fields": ["model", "input_tokens"],
            "need_clarification": False, "clarification_question": None,
        }

    normalized = re.sub(r"\s+", "", question).lower()
    if "达人计划" in normalized and any(word in normalized for word in ["能办理", "可以办理", "现在能", "能不能办", "可以办吗"]):
        return {
            "intent": "rule", "age": None, "budget": None, "package_price": None,
            "package_type": "creator", "model": None, "input_tokens": None,
            "monthly_mt": None, "user_type": None, "usage_scenario": None,
            "updated_fields": [], "need_clarification": False,
            "clarification_question": None,
        }
    if any(word in normalized for word in ["月底没花完", "月底没有花完", "月底没用完", "月底没有用完", "月底没剩下"]):
        return {
            "intent": "rule", "age": None, "budget": None, "package_price": None,
            "package_type": None, "model": None, "input_tokens": None,
            "monthly_mt": None, "user_type": None, "usage_scenario": None,
            "updated_fields": [], "need_clarification": False,
            "clarification_question": None,
        }
    if "话费" in normalized and any(word in normalized for word in ["mt", "token", "移动token"]):
        return {
            "intent": "rule", "age": None, "budget": None, "package_price": None,
            "package_type": None, "model": None, "input_tokens": None,
            "monthly_mt": None, "user_type": None, "usage_scenario": None,
            "updated_fields": [], "need_clarification": False,
            "clarification_question": None,
        }
    if "不方便提供年龄" in normalized or "暂时不提供年龄" in normalized:
        return {
            "intent": "rule", "age": None, "budget": None, "package_price": None,
            "package_type": "student", "model": None, "input_tokens": None,
            "monthly_mt": None, "user_type": "student", "usage_scenario": None,
            "updated_fields": ["user_type"], "need_clarification": False,
            "clarification_question": None,
        }
    if re.search(r"输入token(?:数量)?(?:为|是|=)?0(?:个)?", normalized):
        return {
            "intent": "estimate", "age": None, "budget": None, "package_price": None,
            "package_type": None, "model": _extract_model_name(question),
            "input_tokens": 0, "monthly_mt": _extract_monthly_mt(question),
            "user_type": None, "usage_scenario": None,
            "updated_fields": ["model", "input_tokens"] + (["monthly_mt"] if _extract_monthly_mt(question) is not None else []),
            "need_clarification": False, "clarification_question": None,
        }

    # “月底没有用完呢？”依赖前文主题，明确续接为知识问答，避免通用澄清。
    normalized_question = re.sub(r"\s+", "", question)
    history_text = "\n".join(
        str(item.get("content", "")) for item in (history or [])[-6:]
        if isinstance(item, dict)
    )
    if any(term in normalized_question for term in ["月底没有用完", "月底没用完", "没用完呢", "没有用完呢"]):
        if any(term in history_text for term in ["MT", "移动Token", "月底", "清零", "会员兑换"]):
            return {
                "intent": "qa", "age": None, "budget": None,
                "package_price": None, "package_type": None, "model": None,
                "input_tokens": None, "monthly_mt": None, "user_type": None,
                "usage_scenario": None, "updated_fields": [],
                "need_clarification": False, "clarification_question": None,
            }

    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT,
        }
    ]

    # 只提供最近8条历史，控制上下文长度
    if isinstance(history, list):
        recent_history = history[-8:]

        for item in recent_history:
            if not isinstance(item, dict):
                continue

            role = item.get("role")
            content = item.get("content")

            if role not in {"user", "assistant"}:
                continue

            if not isinstance(content, str) or not content.strip():
                continue

            messages.append({
                "role": role,
                "content": content.strip()[:2000],
            })

    messages.append({
        "role": "user",
        "content": f"请提取以下当前问题中的意图和参数：\n{question.strip()}",
    })

    try:
        # 统一通过赛事MoMA接口调用模型
        response = chat(
            messages,
            temperature=0
        )

        data = parse_json_result(response)

        result = validate_parameters(data)

        # 年龄语义二次校验：不能仅凭数值合法就把预算金额写入年龄。
        if result.get("age") is not None and not _has_explicit_age_evidence(question, history):
            result["age"] = None
            result["updated_fields"] = [
                field for field in result.get("updated_fields", [])
                if field != "age"
            ]

        # 明确预算金额由当前句子的货币语义兜底。
        explicit_budget = _extract_explicit_budget(question)
        explicit_age = _extract_explicit_age(question)
        if explicit_budget is not None:
            result["budget"] = explicit_budget
            if "budget" not in result["updated_fields"]:
                result["updated_fields"].append("budget")
        if explicit_age is not None:
            result["age"] = explicit_age
            if "age" not in result["updated_fields"]:
                result["updated_fields"].append("age")
            # “年龄改成28岁”中的28只能更新年龄，不能被模型误当作预算。
            if explicit_budget is None:
                result["budget"] = None
                result["updated_fields"] = [f for f in result["updated_fields"] if f != "budget"]

        # 兜底：模型有提取出明确非空参数却漏写 updated_fields 时，
        # 将这些非空字段视为本轮更新；null 仍只在模型明确标记时清除。
        inferred_fields = [
            field for field in ALLOWED_FIELDS
            if result.get(field) is not None
        ]
        result["updated_fields"] = list(dict.fromkeys(
            result.get("updated_fields", []) + inferred_fields
        ))

        # 推荐套餐不强制要求预算
        if (
            result["intent"] == "recommend"
            and result["budget"] is None
            and result["need_clarification"]
            and result["clarification_question"]
        ):
            clarification = result["clarification_question"]

            if "预算" in clarification:
                result["need_clarification"] = False
                result["clarification_question"] = None

        return result

    except Exception as exc:
        # 不向用户暴露API密钥、请求头等内部信息
        print(
            f"[parameter_extractor] 参数提取失败："
            f"{type(exc).__name__}: {exc}"
        )

        return build_fallback_result(
            "刚才没有准确识别你的需求，请换一种说法再描述一次。"
        )


# ============================================================
# 8. 本地结构校验，不调用MoMA
# ============================================================

if __name__ == "__main__":
    test_cases = [
        {
            "name": "正常推荐参数",
            "data": {
                "intent": "recommend",
                "age": 25,
                "budget": 100,
                "user_type": "student",
                "updated_fields": ["age", "budget", "user_type"],
            },
        },
        {
            "name": "没有预算也可以推荐",
            "data": {
                "intent": "recommend",
                "age": 22,
                "budget": None,
                "updated_fields": ["age"],
            },
        },
        {
            "name": "套餐价格查询",
            "data": {
                "intent": "package_query",
                "package_price": 79,
                "package_type": "student",
                "updated_fields": ["package_price", "package_type"],
            },
        },
    ]

    for case in test_cases:
        result = validate_parameters(case["data"])

        print(f"\n测试：{case['name']}")
        print(json.dumps(
            result,
            ensure_ascii=False,
            indent=2
        ))

    print("\n本地参数校验测试完成。")
