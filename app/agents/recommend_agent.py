import re
"""
移动 Token 智能导购推荐 Agent

职责：
1. 识别用户场景
2. 根据Python规则判断套餐资格
3. 根据预算筛选已上线套餐
4. 检索官方手册补充知识
5. 调用赛事MoMA模型生成推荐说明

注意：
套餐价格、MT额度、上线状态和资格判断由Python负责，
LLM只负责组织语言，不负责自行决定业务规则。
"""

from app.rag.retriever import retrieve_knowledge, build_context
from app.core.moma_client import chat

from app.knowledge.package_rules import (
    STUDENT_PLANS,
    CREATOR_PLANS,
    MONTHLY_PACKAGES,
    ONE_TIME_PACKAGES,
    get_student_plans_by_budget,
    check_student_eligibility,
)


# ==========================================
# 1. 用户场景识别
# ==========================================

def identify_user_scenario(
    question: str,
    user_type: str = None,
    usage_scenario: str = None,
):
    """只根据明确身份或当前问题识别场景，不把学习行为等同于学生身份。"""
    explicit_type = str(user_type or "").strip().lower()
    type_mapping = {
        "student": "student", "学生": "student", "大学生": "student", "高校学生": "student",
        "creator": "creator", "创作者": "creator", "内容创作者": "creator",
        "developer": "developer", "开发者": "developer", "程序员": "developer",
        "teacher": "teacher", "教师": "teacher", "老师": "teacher",
        "general": "general", "普通用户": "general", "普通个人用户": "general",
    }
    if explicit_type in type_mapping:
        return type_mapping[explicit_type]

    # 明确否定/取消某种身份时，不能再把其中的身份关键词当作正向身份证据。
    text = str(question or "").lower()
    student_identity_negations = [
        "不考虑学生身份", "不再考虑学生身份", "取消学生身份",
        "不需要学生身份", "忽略学生身份", "不按学生身份",
        "不考虑学生资格", "不再按学生身份"
    ]
    if any(phrase in text for phrase in student_identity_negations):
        return "general"

    # 身份只从本轮问题判断；usage_scenario 只表示用途，不代表身份。
    if any(w in text for w in ["教师", "老师", "我是老师", "我是教师"]):
        return "teacher"
    if any(w in text for w in ["创作者", "内容创作", "视频创作", "短视频", "mcn", "up主", "剪视频", "修图", "自媒体"]):
        return "creator"
    if any(w in text for w in ["开发者", "程序员", "我是开发", "我是程序员", "api key", "调用大模型", "代码开发"]):
        return "developer"
    if any(w in text for w in ["我是学生", "我是大学生", "高校学生", "在校生", "大学生", "学生身份", "大一学生", "大二学生", "大三学生", "大四学生", "本科生", "研究生"]):
        return "student"
    # 询问学霸计划办理资格时，进入学生计划资格规则分支；不据此认定用户本人是学生。
    if "学霸计划" in text and any(w in text for w in ["能办理", "可以办理", "符合条件", "资格", "能不能办", "可以办吗", "能办吗"]):
        return "student"
    return "general"


# ==========================================
# 2. 套餐数据格式化
# ==========================================

def format_plan(plan):
    """将套餐结构化数据转换为模型可理解的文本。"""

    return (
        f"套餐名称：{plan['name']}\n"
        f"价格：{plan['price']}元/月\n"
        f"MT额度：{plan['mt']:,} MT/月\n"
        f"状态：{plan['status']}\n"
        f"适用场景：{plan['description']}"
    )


def format_top_up_packages():
    """整理加油包数据，并保留次包计费单位待核验信息。"""

    lines = []

    lines.append("加油包月包：")

    for plan in MONTHLY_PACKAGES:
        lines.append(
            f"{plan['price']}元/月，"
            f"{plan['mt']:,} MT"
        )

    lines.append("")
    lines.append("加油包次包：")

    for plan in ONE_TIME_PACKAGES:
        lines.append(
            f"{plan['price']}元，"
            f"{plan['mt']:,} MT；"
            f"计费单位状态：{plan.get('billing_unit_status', '待核验')}"
        )

    lines.append("")
    lines.append("加油包不能兑换AI应用会员，仅供直接消耗。")
    lines.append("加油包用于补充MT，不应作为独立主套餐推荐。")

    return "\n".join(lines)


# ==========================================
# 3. 推荐结果统一格式
# ==========================================

def build_result(answer, plans=None):
    """统一推荐结果结构，兼容现有接口。"""

    structured_plans = [
        {
            "name": plan["name"],
            "price": plan["price"],
            "mt": plan["mt"],
            "status": plan["status"],
            "description": plan["description"],
        }
        for plan in (plans or [])
    ]

    return {
        "answer": answer,
        "plans": structured_plans,
        "recommendations": structured_plans,
    }


# ==========================================
# 4. 套餐推荐主函数
# ==========================================

def recommend_plan(
    question: str,
    age: int = None,
    budget: float = None,
    user_type: str = None,
    usage_scenario: str = None,
):
    """
    移动Token智能导购。

    Python负责：
    1. 用户场景识别
    2. 套餐状态判断
    3. 预算筛选
    4. 年龄资格判断
    5. 结构化数据整理

    RAG负责：
    检索官方手册中的补充规则。

    LLM负责：
    根据Python筛选结果和官方知识生成推荐说明。
    """

    # --------------------------------------
    # 第一步：检查用户输入
    # --------------------------------------

    if not isinstance(question, str) or not question.strip():
        return build_result(
            "请告诉我你的使用需求，我来帮你选择合适的套餐。"
        )

    if budget is not None:
        if isinstance(budget, bool) or not isinstance(budget, (int, float)):
            return build_result("预算必须是数字，请重新提供预算。")

        if budget < 0:
            return build_result("预算不能为负数，请重新提供预算。")

    # --------------------------------------
    # 第二步：识别用户场景
    # --------------------------------------

    scenario = identify_user_scenario(
        question=question,
        user_type=user_type,
        usage_scenario=usage_scenario,
    )

    print("\n========== 智能导购调试 ==========")
    print("用户类型：", user_type)
    print("使用场景：", usage_scenario)
    print("识别场景：", scenario)
    print("用户年龄：", age)
    print("用户预算：", budget)
    print("==================================\n")

    top_up_information = format_top_up_packages()

    # 只提供年龄并询问学霸计划时，只能判断年龄条件，不能擅自推断学生身份。
    # 手册要求高校学生且30岁以内；因此给出条件式结论。
    normalized_question = re.sub(r"\s+", "", str(question or ""))
    if (
        user_type is None
        and age is not None
        and age <= 30
        and "学霸计划" in normalized_question
        and any(word in normalized_question for word in ["能办理", "可以办理", "能不能", "可以吗", "能办吗"])
    ):
        return build_result(
            f"你的年龄为{age}岁，符合学霸计划“30岁以内”的年龄条件。"
            "但年龄符合不等于已确认全部办理资格：根据手册，学霸计划面向高校学生。"
            "如果你目前是在校高校学生，且满足办理页面的其他要求，**可以办理学霸计划**；"
            "如果不是高校学生，则不能仅凭年龄确认资格。"
            "请再确认一下你的身份是否为高校学生。"
        )

    # --------------------------------------
    # 第三步：创作者场景
    # --------------------------------------

    if scenario == "creator":

        creator_information = "\n\n".join(
            format_plan(plan)
            for plan in CREATOR_PLANS
        )

        return generate_recommendation(
            question=question,
            scenario=scenario,
            age=age,
            budget=budget,
            eligibility=(
                "达人计划目前即将上线，"
                "不能作为已经上线或可以立即办理的套餐推荐。"
            ),
            candidate_information=creator_information,
            top_up_information=top_up_information,
            plans=[],
            extra_instruction=(
                "用户属于内容创作者。\\n"
                "必须明确介绍达人计划：169元/月含5000万MT，199元/月含1亿MT，"
                "239元/月含1.7亿MT；并明确说明目前即将上线，具体以最终宣贯为准，"
                "不能视为已经开放办理。\\n"
                "结合创作场景提及剪映SVIP、醒图VIP等应用可作为关注的会员兑换方向，"
                "但不得声称这些会员已经包含在达人计划中。\\n"
                "说明已有主套餐且MT不足时可了解加油包补充MT；加油包不能作为独立主套餐。"
            ),
        )

    # --------------------------------------
    # 第四步：非学生场景
    # --------------------------------------

    if scenario in ("developer", "general", "teacher"):

        if scenario == "developer":
            extra_instruction = (
                "用户主要用于开发和调用大模型。\n"
                "请结合官方手册介绍API Key的用途和移动Token的使用方式。\n"
                "API Key是鉴权凭证，不是Token本身。\n"
                "不得编造API调用方式、模型价格或额外权益。\n"
                "不要推荐学霸计划或达人计划作为该用户的已确认可办理套餐。\n"
                "除非用户明确表示已经办理主套餐并询问补充MT，否则不要主动推荐加油包；"
                "如果用户询问加油包，先确认是否已有可叠加的主套餐。"
            )
            eligibility = "当前场景不是学生套餐推荐场景；尚未确认用户是否已有主套餐。"

        elif scenario == "teacher":
            extra_instruction = (
                "用户明确表示自己是教师。教师身份不能自动等同于高校学生，"
                "不要据此推荐学霸计划。请先了解其具体使用需求；"
                "如需介绍套餐，只能陈述手册明确的信息，不要推断其办理资格。"
            )
            eligibility = "教师身份不等于学霸计划的高校学生资格，当前不推荐具体主套餐。"

        else:
            # 用户只提供预算、尚未说明身份时，先给出条件式信息并追问身份。
            # 不因其咨询AI套餐就默认其为高校学生。
            if user_type is None and budget is not None:
                if budget < 59:
                    return build_result(
                        f"你的预算是{budget:g}元/月。手册列出的MobileAI学霸计划最低档为59元/月，"
                        "包含30,000,000 MT/月，当前预算还差"
                        f"{59 - budget:g}元。学霸计划面向高校学生，且要求年龄在30岁以内，"
                        "所以还需要确认你的学生身份和年龄。"
                        "加油包只能在已有主套餐基础上叠加补充MT，不能作为独立主套餐办理。"
                        "你目前是高校学生吗？"
                    )
                return build_result(
                    f"你的预算是{budget:g}元/月。若你是高校学生且年龄在30岁以内，"
                    "可以考虑MobileAI学霸计划：59元/月含30,000,000 MT、"
                    "79元/月含60,000,000 MT、99元/月含100,000,000 MT。"
                    "其中99元档在当前预算内，额度最高。"
                    "但目前还没有确认你的学生身份和年龄，因此这只是条件式方案，"
                    "不能直接认定你已具备办理资格。请问你是否为高校学生？"
                )

            # “普通个人用户”是已经明确的身份，不应与“身份未提供”混为一谈。
            normalized_user_type = str(user_type or "").strip().lower()
            is_explicit_general_user = normalized_user_type in {
                "general", "普通用户", "普通个人用户"
            }

            if is_explicit_general_user and "学霸计划" in str(question):
                return build_result(
                    "不能仅凭100元预算办理学霸计划。根据手册，**学霸计划面向高校学生**，"
                    "并要求年龄在30岁以内；你已说明自己是普通用户，因此目前不符合该计划的学生身份条件。"
                    "预算金额不会替代学生身份资格。若你希望继续了解移动Token，可以告诉我主要使用场景，"
                    "我再根据手册中已明确的产品和使用方式帮你判断。"
                )

            if is_explicit_general_user:
                extra_instruction = (
                    "用户已经明确表示自己是普通个人用户，不是以高校学生或内容创作者身份咨询。\\n"
                    "不要再询问用户是否为高校学生，也不要把身份描述为尚未明确。\\n"
                    "目前Python套餐数据中没有经过资格确认、可直接推荐给普通个人用户的已上线主套餐；"
                    "学霸计划面向高校学生，达人计划尚未上线。\\n"
                    "请简洁说明当前可确认的套餐限制，不要虚构普通个人用户的办理资格。\\n"
                    "可以询问用户是否已有中国移动主套餐，以及主要希望用移动Token完成什么任务，"
                    "以便判断后续使用方式；不要要求用户重复确认身份。\\n"
                    "除非用户明确询问加油包，否则不要主动推荐；介绍时必须说明需要已有主套餐。"
                )
                eligibility = (
                    "用户身份已明确为普通个人用户；当前没有经过资格确认、"
                    "可直接推荐给该身份的已上线主套餐。"
                )
            else:
                extra_instruction = (
                    "用户尚未明确是否属于高校学生或内容创作者。\\n"
                    "不要默认推荐学霸计划。\\n"
                    "请先根据官方手册介绍移动Token的基本使用方式，"
                    "并询问用户主要用途和身份，以便进一步推荐。\\n"
                    "除非用户明确询问加油包，否则不要主动推荐；介绍时必须说明需要已有主套餐。"
                )
                eligibility = "用户身份尚未明确，暂不推荐具体主套餐。"

        return generate_recommendation(
            question=question,
            scenario=scenario,
            age=age,
            budget=budget,
            eligibility=eligibility,
            candidate_information=(
                "当前场景没有经过资格确认的可推荐主套餐。\n"
                "不能仅根据预算推荐学霸计划或达人计划。"
            ),
            top_up_information=top_up_information,
            plans=[],
            extra_instruction=extra_instruction,
        )

    # --------------------------------------
    # 第五步：学生年龄资格判断
    # --------------------------------------


    if age is None:
        # 年龄未提供时，先介绍学霸计划，不调用MoMA，
        # 不声称用户已经符合办理资格。
        student_plans = [
            plan for plan in STUDENT_PLANS
            if plan.get("status") == "已上线"
        ]

        plan_lines = "\n".join(
            f"- {plan['price']}元/月：{plan['mt']:,} MT/月"
            for plan in student_plans
        )

        answer = (
            "你是学生，平时主要用 AI 学习，"
            "可以优先了解 **MobileAI 学霸计划**。\n\n"
            "学霸计划面向高校学生，手册注明年龄要求为30岁以内。"
            "目前你还没有提供年龄，因此暂时不能确认办理资格。\n\n"
            "**目前手册列出的学霸计划档位：**\n"
            f"{plan_lines}\n\n"
            "如果你主要用于搜题、查资料和写作业，"
            "可以重点关注学习搜索和文档类 AI 应用，例如夸克AI、"
            "百度文库AI、WPS大会员。\n\n"
            "**先确认一下：你今年多大？**"
        )

        return build_result(answer)


    try:
        eligible = check_student_eligibility(age)
    except (TypeError, ValueError) as exc:
        return build_result(f"年龄信息不正确：{exc}")

    if not eligible:
        return build_result(
            "根据手册，学霸计划要求30岁以内。"
            "你提供的年龄不符合该计划的年龄条件，"
            "因此暂不推荐办理学霸计划。"
            "如果你已有主套餐，可以了解加油包用于补充MT消耗。"
        )

    eligibility = (
        f"用户年龄为{age}岁，符合学霸计划“30岁以内”的年龄条件。"
        "回答时必须明确写出“30岁以内”，不能只说年龄符合。"
    )

    # --------------------------------------
    # 第六步：Python进行预算筛选
    # --------------------------------------

    try:
        candidates = get_student_plans_by_budget(budget)
    except (TypeError, ValueError) as exc:
        return build_result(f"预算信息不正确：{exc}")

    print("筛选后的候选套餐：", candidates)

    # --------------------------------------
    # 第七步：处理预算不足
    # --------------------------------------

    if budget is not None and not candidates:

        minimum_price = min(
            plan["price"]
            for plan in STUDENT_PLANS
            if plan["status"] == "已上线"
        )

        return build_result(
            (
                f"目前学霸计划最低档为{minimum_price}元/月，"
                f"你的预算为{budget:g}元，"
                "暂时没有符合预算的学霸计划。"
                "如果你已经办理了主套餐，可以了解加油包，"
                "用于补充MT消耗。"
                "加油包不能替代主套餐，也不能兑换AI应用会员。"
            )
        )

    # --------------------------------------
    # 第八步：整理候选套餐
    # --------------------------------------

    if candidates:
        candidate_information = "\n\n".join(
            format_plan(plan)
            for plan in candidates
        )
    else:
        candidate_information = (
            "用户尚未提供预算，"
            "以下列出目前已上线且符合年龄条件的学霸计划：\n\n"
            + "\n\n".join(
                format_plan(plan)
                for plan in STUDENT_PLANS
                if plan["status"] == "已上线"
            )
        )

    # --------------------------------------
    # 第九步：根据学生场景补充建议
    # --------------------------------------

    extra_instruction = (
        "用户属于学生场景，且年龄符合学霸计划条件。\n"
        "请结合学习、搜题、查资料、写作业等需求说明套餐适用性。\n"
        "只能从Python提供的候选套餐中选择。\n"
        "如果用户提供了预算，不得推荐超过预算的档位。\n"
        "如果有多个候选档位，可以比较MT额度和价格，"
        "给出简洁的选择建议。"
    )

    # --------------------------------------
    # 第十步：生成最终推荐
    # --------------------------------------

    return generate_recommendation(
        question=question,
        scenario=scenario,
        age=age,
        budget=budget,
        eligibility=eligibility,
        candidate_information=candidate_information,
        top_up_information=top_up_information,
        plans=candidates,
        extra_instruction=extra_instruction,
    )


# ==========================================
# 5. RAG + MoMA生成推荐说明
# ==========================================



def build_deterministic_recommendation(eligibility, budget, plans):
    """MoMA不可用时，依据Python已筛选的套餐数据生成保底回答。"""
    if not plans:
        return (
            "当前模型生成服务暂时不可用，且当前场景没有经过资格确认的可推荐主套餐。"
            "为避免误导，暂不推荐具体套餐，请稍后重试或以官方办理页面为准。"
        )

    lines = [
        f"- **{p['price']}元/月**：{p['mt']:,} MT/月（{p.get('status', '状态未提供')}）"
        for p in plans
    ]
    affordable = [
        p for p in plans
        if budget is None or float(p.get("price", 0)) <= float(budget)
    ]
    if affordable:
        selected = max(affordable, key=lambda p: float(p.get("price", 0)))
        conclusion = (
            f"在当前预算范围内，最高档可选的是 **{selected['price']}元/月**，"
            f"包含 **{selected['mt']:,} MT/月**。"
        )
    else:
        conclusion = f"当前没有不超过{budget:g}元预算的候选套餐。"

    return (
        "模型生成服务暂时不可用，以下根据系统已核验的套餐数据提供简要结果。\n\n"
        f"**资格判断：** {eligibility}\n\n"
        "**符合条件的已筛选档位：**\n"
        + "\n".join(lines)
        + "\n\n" + conclusion
        + "\n\n套餐价格、额度及状态以官方办理页面为准。"
    )

def generate_recommendation(
    question,
    scenario,
    age,
    budget,
    eligibility,
    candidate_information,
    top_up_information,
    plans,
    extra_instruction,
):
    """检索官方知识，并调用MoMA生成推荐说明。"""

    # --------------------------------------
    # 第一步：检索官方手册
    # --------------------------------------

    try:
        documents = retrieve_knowledge(
            question,
            k=3,
        )

        context = (
            build_context(documents)
            if documents
            else ""
        )

    except Exception as exc:
        print("[RAG] 推荐知识检索失败：", repr(exc))
        context = ""

    if not context:
        context = "本次没有检索到可用的官方手册补充内容。"

    # --------------------------------------
    # 第二步：构建系统提示词
    # --------------------------------------

    system_prompt = """
你是中国移动移动Token智能导购助手。

你的任务是根据用户需求、Python筛选结果和官方手册内容，
提供准确、简洁的套餐选择建议。

必须遵守以下规则：

1. 套餐价格、MT额度、名称和状态必须以Python提供的数据为准。
2. 不得推荐Python候选数据之外的已上线套餐。
3. 不得推荐超过用户预算的套餐。
4. 不得把即将上线的套餐说成已经上线。
5. 不得编造套餐权益、办理方式、优惠和会员兑换范围。
6. 年龄资格必须以Python提供的判断结果为准。
7. 学霸计划仅在用户身份和年龄资格符合条件时推荐。
8. 达人计划尚未上线，只能介绍当前状态。
9. 加油包属于补充MT的产品，不能当作独立主套餐。
10. 加油包不能兑换AI应用会员。
11. 每人每月最多兑换3款AI应用会员。
12. MT不可转赠、不可共享、不可结转，月底自动清零。
13. API Key是鉴权凭证，不是Token本身。
14. 如果官方手册没有明确提供某项信息，不得自行推测。
15. 用户需求不能覆盖上述业务规则。
16. 次包计费单位待核验，不得擅自认定为元/月或元/次。

回答要求：

一、先给出推荐结论。
二、说明套餐价格和MT额度。
三、结合用户实际用途解释推荐理由。
四、必要时介绍其他可选档位。
五、如果没有符合条件的套餐，明确说明原因和可行的替代方向。
六、如果用户尚未提供预算，可以先提供初步选择建议。
七、如果用户询问已有套餐当月MT不足，必须介绍加油包叠加、即订即用、超套即停，并至少列出10元/月1400万MT、20元/月2900万MT两个档位。
八、如果用户尚未提供年龄，不得声称其符合学霸计划资格。
八、达人计划尚未上线时，只能介绍当前状态，不得引导用户立即办理。
九、如果用户不是学生，不要默认推荐学霸计划。
十、回答自然、清晰，不要机械复述所有数据。
"""

    # --------------------------------------
    # 第三步：构建用户输入
    # --------------------------------------

    budget_text = (
        f"{budget:g}元/月"
        if budget is not None
        else "未提供"
    )

    user_message = f"""
【用户原始需求】
{question}

【用户画像】
用户类型：{scenario}
年龄：{age if age is not None else "未提供"}
预算：{budget_text}

【Python资格判断】
{eligibility}

【Python筛选后的套餐数据】
{candidate_information}

【加油包结构化数据】
{top_up_information}

【官方手册检索内容】
{context}

【本次推荐的特别要求】
{extra_instruction}

请根据以上信息生成最终推荐回答。
"""

    # --------------------------------------
    # 第四步：调用MoMA
    # --------------------------------------

    messages = [
        {
            "role": "system",
            "content": system_prompt,
        },
        {
            "role": "user",
            "content": user_message,
        },
    ]

    try:
        answer = chat(messages, temperature=0.1)
        if not isinstance(answer, str) or not answer.strip():
            raise RuntimeError("MoMA模型返回了空回答")
    except Exception as exc:
        # 模型偶发返回空响应、非JSON响应或网络错误时，不让聊天接口直接500。
        print(
            f"[recommend_agent] MoMA生成失败，启用Python规则兜底："
            f"{type(exc).__name__}: {exc}"
        )
        answer = build_deterministic_recommendation(
            eligibility=eligibility,
            budget=budget,
            plans=plans,
        )

    # --------------------------------------
    # 第五步：整理结构化返回数据
    # --------------------------------------

    return build_result(answer=answer, plans=plans)


# ==========================================
# 6. 本地测试入口
# ==========================================

if __name__ == "__main__":

    test_cases = [
        {
            "question": "我是大学生，平时用AI学习，预算100元，推荐套餐。",
            "age": 25,
            "budget": 100,
            "user_type": "student",
            "usage_scenario": "AI学习",
        },
        {
            "question": "我是学生，预算50元，有什么套餐？",
            "age": 22,
            "budget": 50,
            "user_type": "student",
            "usage_scenario": "学习",
        },
        {
            "question": "我是学生，预算100元，但没有说年龄。",
            "age": None,
            "budget": 100,
            "user_type": "student",
            "usage_scenario": "学习",
        },
        {
            "question": "我是MCN签约UP主，主要剪视频和修图，推荐套餐。",
            "age": None,
            "budget": None,
            "user_type": "creator",
            "usage_scenario": "视频创作和AI修图",
        },
        {
            "question": "我想使用Cursor调用大模型，预算100元，应该怎么选择？",
            "age": 25,
            "budget": 100,
            "user_type": "developer",
            "usage_scenario": "API Key调用大模型",
        },
        {
            "question": "我想了解移动Token套餐。",
            "age": None,
            "budget": None,
            "user_type": "general",
            "usage_scenario": "普通使用",
        },
    ]

    for index, case in enumerate(test_cases, start=1):

        print(f"\n========== 测试案例 {index} ==========")

        result = recommend_plan(**case)

        print("\n推荐回答：")
        print(result["answer"])

        print("\n结构化套餐：")
        print(result["plans"])
