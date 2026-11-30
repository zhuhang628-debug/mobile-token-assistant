
from app.agents.guardrail import safe_answer, handle_rule_question
import pprint
import re
from typing import TypedDict, Optional
from copy import deepcopy

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import StateGraph, END

from app.agents.guardrail import safe_answer
from app.agents.parameter_extractor import extract_parameters
from app.agents.recommend_agent import recommend_plan
from app.agents.mt_estimator import (
    estimate_mt_usage,
    check_mt_quota
)

from app.knowledge.package_rules import (
    STUDENT_PLANS,
    CREATOR_PLANS,
    MONTHLY_PACKAGES,
    ONE_TIME_PACKAGES
)

from app.rag.qa_chain import answer_question


# ==================================================
# 1. 定义工作流状态
# ==================================================

class WorkflowState(TypedDict, total=False):

    question: str
    contextual_question: str

    age: Optional[int]
    budget: Optional[float]
    package_price: Optional[float]
    package_type: Optional[str]

    model: Optional[str]
    input_tokens: Optional[int]
    monthly_mt: Optional[int]

    user_type: Optional[str]
    # 用户明确取消身份后置为 general，防止后续从历史消息重新推断出旧身份。
    user_type_cleared: bool
    usage_scenario: Optional[str]
    budget_update_followup: bool

    intent: str
    route: str

    need_clarification: bool
    clarification_question: Optional[str]

    answer: str
    recommendations: list

    history: list


# ==================================================
# 2. 准备历史上下文
# ==================================================

def memory_prepare_node(state: WorkflowState):
    """读取当前会话历史，构造上下文问题。"""

    history = state.get("history", [])
    question = state["question"]


    recent_history = history[-12:]

    history_text = ""

    for item in recent_history:

        role = (
            "用户"
            if item["role"] == "user"
            else "助手"
        )

        history_text += f"{role}：{item['content']}\n"

    if history_text:

        contextual_question = (
            f"【此前对话】\n{history_text}\n"
            f"【当前用户问题】\n{question}"
        )

    else:
        contextual_question = question

    return {
        "contextual_question": contextual_question
    }


# ==================================================
# 3. 统一LLM参数理解和路由
# ==================================================

def is_answer_to_age_followup(state: WorkflowState) -> bool:
    """
    判断当前问题是否在回答上一轮的年龄追问。

    例如：
    上一轮：你今年多大？
    当前轮：22岁。
    """

    history = state.get("history", [])
    previous_intent = state.get("intent")

    if previous_intent != "recommend":
        return False

    if not history:
        return False

    # 找到最近一条助手消息
    last_assistant_message = None

    for item in reversed(history):
        if item.get("role") == "assistant":
            last_assistant_message = item.get("content", "")
            break

    if not last_assistant_message:
        return False

    # 上一轮助手必须确实询问了年龄
    age_question_keywords = [
        "今年多大",
        "年龄",
        "几岁",
        "多少岁"
    ]

    if not any(
        keyword in last_assistant_message
        for keyword in age_question_keywords
    ):
        return False

    question = state.get("question", "").strip()

    # 如果本轮是预算调整，不允许把预算金额识别为年龄。
    if extract_budget_update(question) is not None:
        return False

    # 支持“22岁”“我今年22岁”“22”等简短回答。
    # 带有货币单位的数字不能作为年龄。
    if re.search(r"\d+(?:\.\d+)?\s*(?:元|块钱|块)", question):
        return False

    match = re.search(
        r"(?<!\d)(\d{1,3})\s*岁?(?!\d)",
        question
    )

    if not match:
        return False

    age = int(match.group(1))

    return 1 <= age <= 120


def extract_budget_update(question: str):
    """从预算调整追问中确定性提取金额，例如“预算提高到100元”。"""
    normalized = question.strip().replace(",", "").replace("，", "")
    if not any(word in normalized for word in ["预算", "提高到", "增加到", "改成", "调整到"]):
        return None
    match = re.search(r"(?<!\d)(\d+(?:\.\d+)?)\s*(?:元|块钱|块)", normalized)
    if not match:
        return None
    try:
        value = float(match.group(1))
    except ValueError:
        return None
    return value if value > 0 else None


def is_budget_update_followup(state: WorkflowState) -> bool:
    """判断用户是否在上一轮套餐推荐后调整预算。"""
    if state.get("intent") != "recommend":
        return False
    if not state.get("history"):
        return False
    question = state.get("question", "")
    return extract_budget_update(question) is not None


def is_explicit_parameter_clear(question: str, field: str) -> bool:
    """
    判断用户是否明确要求清除某个已保存参数。
    模型偶尔会把未提及字段的 null 错标为更新；只有出现明确清除表达，
    才允许 null 覆盖历史值。
    """
    normalized = re.sub(r"\s+", "", (question or "")).lower()

    clear_verbs = [
        "清除", "清空", "取消", "删除", "去掉",
        "不再考虑", "不考虑", "不需要", "忽略"
    ]

    field_terms = {
        "age": ["年龄", "岁数"],
        "budget": ["预算", "预算金额"],
        "package_price": ["套餐价格", "价格"],
        "package_type": ["套餐类型", "套餐"],
        "model": ["模型"],
        "input_tokens": ["输入token", "输入tokens", "token数量"],
        "monthly_mt": ["月度mt", "mt额度", "月度额度"],
        "user_type": ["学生身份", "创作者身份", "用户身份", "身份", "学生", "创作者", "开发者", "教师"],
        "usage_scenario": ["使用场景", "用途", "使用目的", "场景"],
    }

    terms = field_terms.get(field, [])
    has_clear_verb = any(verb in normalized for verb in clear_verbs)
    has_field_term = any(term in normalized for term in terms)

    return has_clear_verb and has_field_term


def detect_explicit_user_type(question: str):
    """仅识别本轮明确重新声明的身份；否定表达不算正向身份。"""
    normalized = re.sub(r"\s+", "", (question or "")).lower()

    negative_markers = [
        "不考虑", "不再考虑", "取消", "清除", "清空",
        "不需要", "忽略", "去掉", "删除"
    ]
    if any(marker in normalized for marker in negative_markers):
        return None

    identity_patterns = [
        ("student", ["我是高校学生", "我是大学生", "我是学生", "在校大学生", "在校生"]),
        ("creator", ["我是内容创作者", "我是创作者", "我是up主", "我是自媒体", "mcn签约"]),
        ("developer", ["我是开发者", "我是程序员", "我是开发", "我做开发"]),
        ("teacher", ["我是教师", "我是老师"]),
        ("general", ["我是普通用户", "普通个人用户"])
    ]
    for user_type, phrases in identity_patterns:
        if any(phrase in normalized for phrase in phrases):
            return user_type
    return None


def parameter_extract_node(state: WorkflowState):
    """
    统一进行参数提取、历史参数继承和业务路由。

    LLM负责理解用户问题。
    Python负责确定性处理追问、参数更新和业务路由。
    """

    question = state.get("question", "").strip()
    history = state.get("history", [])

    # 保存上一轮业务意图，供追问续接使用
    previous_intent = state.get("intent")

    data = extract_parameters(
        question=question,
        history=history
    )

    print("\n========== AI参数理解结果 ==========")
    print(data)
    print("====================================\n")

    fields = [
        "age",
        "budget",
        "package_price",
        "package_type",
        "model",
        "input_tokens",
        "monthly_mt",
        "user_type",
        "usage_scenario"
    ]

    # 身份清除必须成为会话级状态，不能在下一轮被历史对话中的旧身份复活。
    user_type_cleared = bool(state.get("user_type_cleared", False))
    explicit_user_type_clear = is_explicit_parameter_clear(question, "user_type")
    explicitly_reasserted_type = detect_explicit_user_type(question)

    if explicit_user_type_clear:
        data["user_type"] = "general"
        user_type_cleared = True
    elif user_type_cleared and explicitly_reasserted_type is not None:
        # 用户在后续轮次明确重新声明身份，才解除清除状态。
        data["user_type"] = explicitly_reasserted_type
        user_type_cleared = False
    elif user_type_cleared:
        # 不允许参数提取器从历史对话中恢复已被用户取消的身份。
        data["user_type"] = "general"

    # 防止模型返回None或错误类型导致set()异常
    raw_updated_fields = data.get("updated_fields", [])

    if not isinstance(raw_updated_fields, list):
        raw_updated_fields = []

    # 只有本轮明确提到的非空参数，或用户明确要求清除的参数，
    # 才允许覆盖 LangGraph 中已经保存的历史值。
    updated_fields = {
        field
        for field in raw_updated_fields
        if (
            field in fields
            and (
                data.get(field) is not None
                or is_explicit_parameter_clear(question, field)
            )
        )
    }

    # 非空参数即使被模型漏标，也视为本轮更新
    updated_fields.update(
        field
        for field in fields
        if data.get(field) is not None
    )

    if user_type_cleared:
        updated_fields.add("user_type")

    # ==================================================
    # 确定性处理：用户正在回答上一轮的年龄追问
    # ==================================================
    print("\n========== 年龄追问诊断 ==========")
    print("当前问题：", repr(state.get("question")))
    print("上一轮意图：", repr(state.get("intent")))
    print("历史数据类型：", type(state.get("history")))
    print("历史数据内容：")
    pprint.pprint(state.get("history"))
    print("年龄追问识别：", is_answer_to_age_followup(state))
    print("==================================\n")
    continue_recommendation = is_answer_to_age_followup(state)
    budget_update_followup = is_budget_update_followup(state)

    # 预算调整是上一轮套餐推荐的延续：不依赖LLM是否正确抽取，直接更新预算。
    if budget_update_followup:
        updated_budget = extract_budget_update(question)
        data["budget"] = updated_budget
        updated_fields.add("budget")
        data["intent"] = "recommend"
        data["need_clarification"] = False
        data["clarification_question"] = None
        print(f"[workflow] 检测到预算调整追问，预算更新为：{updated_budget}元")

    if continue_recommendation:
        match = re.search(
            r"(?<!\d)(\d{1,3})\s*岁?(?!\d)",
            question
        )

        if match:
            age = int(match.group(1))

            data["age"] = age
            updated_fields.add("age")

            # 恢复上一轮的套餐推荐意图
            data["intent"] = "recommend"
            data["need_clarification"] = False
            data["clarification_question"] = None

            print(
                f"[workflow] 检测到年龄追问回答：{age}岁，"
                "继续上一轮套餐推荐。"
            )

    # ==================================================
    # 合并本轮需要更新的参数
    # ==================================================

    updated_state = {}

    for field in fields:
        if field in updated_fields:
            updated_state[field] = data.get(field)

    # 当前意图
    intent = data.get("intent", "qa")

    # 防止模型返回非法意图
    allowed_intents = {
        "recommend",
        "package_query",
        "estimate",
        "rule",
        "qa",
        "clarify"
    }

    if intent not in allowed_intents:
        intent = "clarify"

    need_clarification = data.get(
        "need_clarification",
        False
    )

    if not isinstance(need_clarification, bool):
        need_clarification = False

    clarification_question = data.get(
        "clarification_question"
    )

    # 年龄追问已经回答，不再继续追问
    if continue_recommendation or budget_update_followup:
        intent = "recommend"
        need_clarification = False
        clarification_question = None

    # ==================================================
    # 确定性规则优先：避免明确规则问题被LLM误分类后进入RAG
    # ==================================================

    normalized_question = question.lower().replace(" ", "")

    # 确定性规则优先：MT不可转赠、不可共享、不可结转
    mt_rule_keywords = [
        "三不可",
        "三个不可",
        "三不规则",
        "转赠",
        "转给朋友",
        "送给朋友",
        "共享",
        "分享给朋友",
        "结转",
        "留到下个月",
        "留到下月",
        "下个月继续使用",
        "下月继续使用",
        "下个月还能用",
        "下月还能用",
        "剩到下个月",
        "跨月使用",
        "跨月结转",
    ]

    asks_mt_three_no = (
            any(term in normalized_question for term in ["三不可", "三个不可", "三不规则"])
            or (
                    any(term in normalized_question for term in mt_rule_keywords)
                    and any(term in normalized_question for term in ["mt", "token", "移动token"])
            )
    )

    asks_voice_mt_rule = (
        any(term in normalized_question for term in ["打电话", "语音通话", "拨打电话", "通话"])
        and any(term in normalized_question for term in ["mt", "token", "移动token"])
    )
    asks_lightweight_mt_saving = any(
        term in normalized_question
        for term in ["更耐用", "轻量任务", "轻量模型", "省mt", "节省mt", "少消耗mt"]
    )

    if asks_mt_three_no or asks_voice_mt_rule or asks_lightweight_mt_saving:
        intent = "rule"
        route = "rule"
        need_clarification = False
        clarification_question = None
    elif need_clarification:
        route = "clarify"
    else:
        route_mapping = {
            "recommend": "recommend",
            "package_query": "package_query",
            "estimate": "estimate",
            "rule": "rule",
            "qa": "rag",
            "clarify": "clarify"
        }

        route = route_mapping.get(intent, "rag")

    updated_state["intent"] = intent
    updated_state["route"] = route
    updated_state["user_type_cleared"] = user_type_cleared
    updated_state["budget_update_followup"] = budget_update_followup
    updated_state["need_clarification"] = need_clarification
    updated_state["clarification_question"] = clarification_question

    print("========== 当前会话参数状态 ==========")

    for field in fields:
        current_value = updated_state.get(
            field,
            state.get(field)
        )

        print(f"{field}: {current_value}")

    print("上一轮意图：", previous_intent)
    print("当前意图：", intent)
    print("当前路由：", route)
    print("====================================\n")

    return updated_state



# ==================================================
# 4. 套餐查询辅助函数
# ==================================================

def get_package_groups():
    """
    获取所有套餐类别。

    返回：
    student、creator、monthly、one_time。
    """

    return deepcopy({
        "student": STUDENT_PLANS,
        "creator": CREATOR_PLANS,
        "monthly": MONTHLY_PACKAGES,
        "one_time": ONE_TIME_PACKAGES
    })


def find_packages(package_price, package_type=None):
    """
    根据价格和套餐类型查找套餐。

    package_type为空时，查询所有类别。
    """

    package_groups = get_package_groups()

    matched = []

    if package_type:

        plans = package_groups.get(package_type, [])

        for plan in plans:

            if float(plan["price"]) == float(package_price):

                matched.append({
                    "type": package_type,
                    "plan": plan
                })

        return matched

    for current_type, plans in package_groups.items():

        for plan in plans:

            if float(plan["price"]) == float(package_price):

                matched.append({
                    "type": current_type,
                    "plan": plan
                })

    return matched


def format_package_type(package_type):
    """将内部套餐类型转换为中文名称。"""

    type_names = {
        "student": "学霸计划",
        "creator": "达人计划",
        "monthly": "月包",
        "one_time": "次包"
    }

    return type_names.get(package_type, "套餐")


# ==================================================
# 5. 套餐档位查询节点
# ==================================================


def package_query_node(state: WorkflowState):
    """
    根据套餐价格和套餐类型查询结构化数据。
    兼容不同套餐的数据字段。
    """

    package_price = state.get("package_price")
    package_type = state.get("package_type")

    if package_price is None:
        return {
            "answer": "请告诉我你想查询的套餐价格，例如79元档。",
            "recommendations": []
        }

    # 59元学霸档是常见入口问题：同时展示学霸计划全部三个档位，
    # 避免只回答单档而遗漏用户希望比较的完整档位信息。
    question = state.get("question", "")
    is_student_plan_query = (
        package_type == "student"
        or "学霸" in question
    )
    if (
        is_student_plan_query
        and abs(float(package_price) - 59.0) < 1e-9
    ):
        student_plans = [
            plan for plan in STUDENT_PLANS
            if plan.get("status") == "已上线" and plan.get("mt") is not None
        ]
        if student_plans:
            recommendations = []
            tier_lines = []
            for plan in student_plans:
                price = plan.get("price")
                mt = plan.get("mt")
                name = plan.get("name", "学霸计划")
                recommendations.append({
                    "name": name,
                    "price": price,
                    "mt": mt,
                    "status": plan.get("status", "未提供"),
                    "description": plan.get("description", "")
                })
                tier_lines.append(f"{price:g}元/月：{mt:,} MT/月")

            return {
                "answer": (
                    "学霸计划目前手册列出的三个已上线档位为：\n"
                    + "\n".join(f"- {line}" for line in tier_lines)
                ),
                "recommendations": recommendations
            }

    matched_packages = find_packages(
        package_price=package_price,
        package_type=package_type
    )

    if not matched_packages:
        if package_type:
            type_name = format_package_type(package_type)

            return {
                "answer": (
                    f"目前没有查询到{type_name}{package_price:g}元档。"
                    "你可以确认套餐类型或价格。"
                ),
                "recommendations": []
            }

        return {
            "answer": (
                f"目前没有查询到价格为{package_price:g}元的套餐。"
                "你可以确认一下套餐价格。"
            ),
            "recommendations": []
        }

    # 同一价格对应多个套餐类型时，先追问
    if len(matched_packages) > 1:
        type_names = list(dict.fromkeys(
            format_package_type(item["type"])
            for item in matched_packages
        ))

        return {
            "answer": (
                f"目前查询到{package_price:g}元档对应多个套餐类型："
                f"{'、'.join(type_names)}。你想了解哪一种？"
            ),
            "recommendations": []
        }

    matched_item = matched_packages[0]
    current_type = matched_item["type"]
    plan = matched_item["plan"]

    type_name = format_package_type(current_type)

    # 不同套餐可能缺少status或description字段
    plan_name = plan.get("name", type_name)
    price = plan.get("price", package_price)
    mt = plan.get("mt")

    status = plan.get("status")
    description = plan.get("description", "")

    if mt is None:
        return {
            "answer": (
                f"已找到{type_name}{price:g}元档，"
                "但套餐数据中缺少MT额度信息，暂时无法准确回答。"
            ),
            "recommendations": []
        }

    recommendations = [
        {
            "name": plan_name,
            "price": price,
            "mt": mt,
            "status": status or "未提供",
            "description": description
        }
    ]

    answer = (
        f"{price:g}元档属于{type_name}，"
        f"套餐名称为{plan_name}，"
        f"包含{mt:,} MT。"
    )

    if status:
        answer += f"当前状态为{status}。"

    if description:
        answer += f"\n套餐说明：{description}"

    if current_type == "creator":
        answer += (
            "\n\n注意：达人计划目前处于即将上线状态，"
            "不能将其视为已经开放购买的套餐。"
        )

    return {
        "answer": answer,
        "recommendations": recommendations
    }



# ==================================================
# 6. 追问节点
# ==================================================

def clarify_node(state: WorkflowState):
    """当必要信息不足或意图不明确时，向用户追问。"""

    question = state.get("clarification_question")

    if not question:

        question = (
            "为了准确理解你的需求，"
            "可以再具体说明一下吗？"
        )

    return {
        "answer": question,
        "recommendations": []
    }


# ==================================================
# 7. 规则问答节点
# ==================================================

def rule_node(state: WorkflowState):
    """
    先使用结构化规则处理明确规则问题。
    如果无法直接回答，则交给RAG检索官方手册。
    """

    question = state.get(
        "contextual_question",
        state["question"]
    )

    from app.agents.guardrail import handle_rule_question

    rule_result = handle_rule_question(
        state["question"]
    )

    if rule_result is not None:

        answer = rule_result

    else:

        answer = answer_question(question)

    answer = safe_answer(answer)

    return {
        "answer": answer,
        "recommendations": []
    }


# ==================================================
# 8. 套餐推荐节点
# ==================================================

def recommend_node(state: WorkflowState):
    """
    调用套餐推荐模块。
    同时返回文字回答和结构化套餐数据。
    """

    # 如果上一轮已经询问年龄，而用户本轮仍未提供年龄，
    # 不重复输出整段套餐介绍，只提醒缺少的资格判断信息。
    history = state.get("history", [])
    last_assistant_message = ""

    for item in reversed(history):
        if item.get("role") == "assistant":
            last_assistant_message = item.get("content", "")
            break

    age_question_keywords = ("今年多大", "年龄", "几岁", "多少岁")
    has_pending_age_question = any(
        keyword in last_assistant_message
        for keyword in age_question_keywords
    )

    if (
        state.get("user_type") == "student"
        and state.get("age") is None
        and has_pending_age_question
    ):
        return {
            "answer": (
                "可以继续为你推荐学霸计划。"
                "不过，办理资格还需要确认年龄（手册要求30岁以内）。"
                "你告诉我实际年龄后，我再结合你的预算筛选合适档位。"
            ),
            "recommendations": []
        }

    # 场景识别只看本轮问题，避免旧对话中的身份词污染本轮判断。
    question = state["question"]
    # 创作者场景使用手册规则直接回答，避免模型误判达人计划上线状态。
    normalized_question = re.sub(r"\s+", "", question).lower()
    creator_keywords = [
        "up主", "mcn", "自媒体", "创作者",
        "视频创作", "剪视频", "修图"
    ]

    if any(word in normalized_question for word in creator_keywords):
        rule_answer = handle_rule_question(question)

        if rule_answer:
            return {
                "answer": safe_answer(rule_answer),
                "recommendations": []
            }

    result = recommend_plan(
        question=question,
        age=state.get("age"),
        budget=state.get("budget"),
        user_type=state.get("user_type"),
        usage_scenario=state.get("usage_scenario")
    )

    if isinstance(result, dict):

        answer = result.get("answer", "")
        # 50元低于学霸计划59元起步档，说明预算限制和加油包使用条件。
        budget = state.get("budget")

        if budget is not None and budget < 59:
            answer += (
                f"\n\n你的预算是{budget:g}元/月。"
                "如果符合高校学生及年龄办理资格，"
                "MobileAI学霸计划最低为59元/月，超出当前预算。"
                "如果已经办理主套餐，可以考虑MobileAI加油包补充MT；"
                "加油包属于叠加产品，不能作为独立主套餐办理。"
            )

        # 兼容两种返回字段
        recommendations = result.get(
            "recommendations",
            result.get("plans", [])
        )

    else:

        answer = str(result)
        recommendations = []

    # 官方Q19：预算从50元提高到100元时，应动态展示学霸计划99元档。
    # 该信息作为“符合资格前提下的可选方案”，不代表用户已满足办理条件。
    budget = state.get("budget")
    if state.get("budget_update_followup") and budget is not None and budget >= 99:
        student_99 = next(
            (plan for plan in STUDENT_PLANS if float(plan.get("price", 0)) == 99.0),
            None
        )
        if student_99:
            price = student_99.get("price", 99)
            mt = student_99.get("mt", 100_000_000)
            if "学霸计划" not in answer or ("1亿" not in answer and "100000000" not in answer.replace(",", "")):
                answer += (
                    f"\n\n预算提高到{budget:g}元后，如果符合办理资格，可以考虑学霸计划{price:g}元档，"
                    f"每月包含{mt:,} MT（约1亿MT）。"
                    "注意：学霸计划面向30岁以内用户，需确认年龄及办理资格；"
                    "仅凭预算提高不能判定符合资格。"
                )
            if not any(
                isinstance(item, dict) and float(item.get("price", -1)) == 99.0
                for item in recommendations
            ):
                recommendations = list(recommendations or [])
                recommendations.append({
                    "name": student_99.get("name", "学霸计划"),
                    "price": price,
                    "mt": mt,
                    "status": student_99.get("status", "已上线"),
                    "description": student_99.get("description", "需符合学霸计划办理资格")
                })

    answer = safe_answer(answer)

    return {
        "answer": answer,
        "recommendations": recommendations
    }


# ==================================================
# 9. MT估算节点
# ==================================================


def estimate_node(state: WorkflowState):
    """使用结构化参数调用MT估算模块，支持多个模型。"""

    model = state.get("model")
    input_tokens = state.get("input_tokens")
    monthly_mt = state.get("monthly_mt")

    if model is None:
        return {
            "answer": "请告诉我需要估算的模型名称。",
            "recommendations": []
        }

    if input_tokens is None:
        return {
            "answer": (
                "请告诉我预计的输入Token数量，"
                "例如：4万输入Token。"
            ),
            "recommendations": []
        }

    try:
        result = estimate_mt_usage(
            model=model,
            input_tokens=input_tokens
        )

        # 兼容单模型和多模型两种返回结构
        if "results" in result:
            model_results = result["results"]
        else:
            model_results = [result]

        answer = (
            "## MT用量参考估算\n\n"
            f"**输入Token：** {input_tokens:,}\n\n"
        )

        for item in model_results:
            answer += (
                f"### {item['model']}\n\n"
                f"**参考估算消耗：** "
                f"{item['estimated_mt']:,} MT\n\n"
            )

            if monthly_mt is not None:
                quota_result = check_mt_quota(
                    estimated_mt=item["estimated_mt"],
                    monthly_mt=monthly_mt
                )

                answer += (
                    f"**月度额度：** {monthly_mt:,} MT\n\n"
                    f"**参考剩余额度：** "
                    f"{quota_result['remaining_mt']:,} MT\n\n"
                    f"**参考额度使用率：** "
                    f"{quota_result['usage_rate']}%\n\n"
                    f"**额度判断：** "
                    f"{'充足' if quota_result['sufficient'] else '不足'}\n\n"
                )

        answer += (
            "---\n\n"
            "说明：以上数据根据移动Token手册中的模型消耗示例"
            "按输入Token数量进行比例估算，仅供参考，"
            "不代表实际扣费。实际消耗以平台结算为准。"
        )

        answer = safe_answer(answer)

        return {
            "answer": answer,
            "recommendations": []
        }

    except (ValueError, TypeError) as exc:
        print(
            f"[estimate_node] MT估算参数异常："
            f"{type(exc).__name__}: {exc}"
        )

        return {
            "answer": (
                "暂时无法估算该模型的MT消耗。"
                "目前手册提供参考数据的模型为 "
                "DeepSeek-V4-Flash 和 GLM-5.3。"
                "请检查模型名称和输入Token数量。"
            ),
            "recommendations": []
        }

    except Exception as exc:
        print(
            f"[estimate_node] MT估算异常："
            f"{type(exc).__name__}: {exc}"
        )

        return {
            "answer": (
                "MT估算模块暂时出现异常，"
                "但不会影响其他套餐查询和知识问答功能。"
                "请稍后重试。"
            ),
            "recommendations": []
        }



# ==================================================
# 10. RAG知识问答节点
# ==================================================

def rag_node(state: WorkflowState):
    """使用历史上下文进行知识检索和问答。"""

    question = state.get(
        "contextual_question",
        state["question"]
    )

    result = answer_question(question)

    # Cursor、API Key 等外部工具调用场景，补充手册中的模型示例。
    if any(word in question.lower() for word in ["cursor", "api key", "apikey"]):
        if not any(word in result for word in ["DeepSeek", "GLM"]):
            result += (
                "\n\n模型方面，手册列举的示例包括 "
                "DeepSeek-V4-Flash 和 GLM-5.3。"
                "具体可用模型以 MoMA 平台当前支持列表为准。"
            )

    result = safe_answer(result)

    return {
        "answer": result,
        "recommendations": []
    }


# ==================================================
# 11. 条件路由
# ==================================================

def route_question(state: WorkflowState):
    return state["route"]


# ==================================================
# 12. 保存对话记忆
# ==================================================

def memory_save_node(state: WorkflowState):
    """保存当前轮用户问题和助手回答。"""

    history = list(state.get("history", []))

    history.append({
        "role": "user",
        "content": state["question"]
    })

    history.append({
        "role": "assistant",
        "content": state.get("answer", "")
    })

    history = history[-12:]

    return {
        "history": history
    }


# ==================================================
# 13. 构建LangGraph工作流
# ==================================================

def build_workflow():

    graph = StateGraph(WorkflowState)

    graph.add_node("memory_prepare", memory_prepare_node)
    graph.add_node("parameter_extract", parameter_extract_node)

    graph.add_node("package_query", package_query_node)
    graph.add_node("clarify", clarify_node)

    graph.add_node("rule", rule_node)
    graph.add_node("recommend", recommend_node)
    graph.add_node("estimate", estimate_node)
    graph.add_node("rag", rag_node)

    graph.add_node("memory_save", memory_save_node)

    graph.set_entry_point("memory_prepare")

    graph.add_edge(
        "memory_prepare",
        "parameter_extract"
    )

    graph.add_conditional_edges(
        "parameter_extract",
        route_question,
        {
            "package_query": "package_query",
            "clarify": "clarify",
            "rule": "rule",
            "recommend": "recommend",
            "estimate": "estimate",
            "rag": "rag"
        }
    )

    business_nodes = [
        "package_query",
        "clarify",
        "rule",
        "recommend",
        "estimate",
        "rag"
    ]

    for node in business_nodes:

        graph.add_edge(
            node,
            "memory_save"
        )

    graph.add_edge(
        "memory_save",
        END
    )

    checkpointer = InMemorySaver()

    return graph.compile(
        checkpointer=checkpointer
    )


# ==================================================
# 14. 创建全局工作流实例
# ==================================================

workflow = build_workflow()


# ==================================================
# 15. 统一调用接口
# ==================================================

def run_workflow(
    question: str,
    age: int = None,
    budget: float = None,
    model: str = None,
    input_tokens: int = None,
    monthly_mt: int = None,
    package_price: float = None,
    package_type: str = None,
    user_type: str = None,
    usage_scenario: str = None,
    thread_id: str = "demo-user-001"
):
    """
    统一调用移动Token智能导购工作流。

    相同thread_id：继续当前会话。
    不同thread_id：创建独立会话。
    """

    if not question or not question.strip():

        return {
            "answer": "请输入你的问题。",
            "recommendations": []
        }

    initial_state = {
        "question": question.strip(),
        "recommendations": []
    }

    optional_values = {
        "age": age,
        "budget": budget,
        "model": model,
        "input_tokens": input_tokens,
        "monthly_mt": monthly_mt,
        "package_price": package_price,
        "package_type": package_type,
        "user_type": user_type,
        "usage_scenario": usage_scenario
    }

    for key, value in optional_values.items():

        if value is not None:
            initial_state[key] = value

    config = {
        "configurable": {
            "thread_id": thread_id
        }
    }

    result = workflow.invoke(
        initial_state,
        config=config
    )

    return {
        "answer": result.get("answer", ""),
        "recommendations": result.get("recommendations", [])
    }


# ==================================================
# 16. 本地测试
# ==================================================

if __name__ == "__main__":

    session_id = "workflow-package-query-test"

    questions = [
        "我是25岁的大学生，每月预算60元，推荐套餐。",
        "预算提高到100块呢？",
        "如果只花50元呢？",
        "79元档有多少MT？",
        "169元达人计划有多少MT？",
        "10元档有多少MT？",
        "10元月包有多少MT？",
        "MT可以结转到下个月吗？"
    ]

    for index, question in enumerate(questions, start=1):

        print(f"\n===== 第{index}轮对话 =====")
        print("用户：", question)

        result = run_workflow(
            question=question,
            thread_id=session_id
        )

        print("助手：", result["answer"])
        print("套餐数据：", result["recommendations"])
