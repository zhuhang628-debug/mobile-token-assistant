
"""
Step 9：规则校验与边界拒答

功能：
1. 对手册中明确规定的业务规则直接回答。
2. 检查模型生成的答案是否违反关键规则。
3. 对没有手册依据的问题交给 RAG 或后续 Agent。
"""

import re

from app.knowledge.package_rules import (
    MT_RULES,
    MAX_MONTHLY_MEMBERSHIPS,
    TOP_UP_RULES,
    CREATOR_PLAN_STATUS,
    STUDENT_PLANS,
    convert_yuan_to_mt
)



def handle_rule_question(question: str):
    """
    使用结构化规则直接回答手册中有明确依据的问题。
    无法确认的问题返回 None，交给 RAG。
    """
    question = question.strip()

    if not question:
        return "请先告诉我你想了解的移动 Token 业务问题。"

    # 1. MT 三不可：统一回答三项规则（忽略大小写及空格差异）
    normalized_question = re.sub(r"\s+", "", question).lower()
    asks_three_no = (
        "三不可" in normalized_question
        or "三个不可" in normalized_question
        or "三不" in normalized_question
    )
    if asks_three_no:
        return (
            "MT 三不可指：**不可转赠、不可共享、不可结转**。\n\n"
            "此外，当月发放的 MT **月底自动清零**，"
            "不能留到下个月继续使用。"
        )

    # 2. 新入网首月规则：资料没有明确说明时，不作“按天折算”的肯定断言。
    if (
        "新入网" in question
        and any(word in question for word in ["首月", "第一个月"])
        and any(word in question for word in ["费用", "额度", "折算", "怎么算", "如何计算"])
    ):
        return (
            "目前提供的《移动Token手册》没有明确说明新入网首月费用、通信资源和 MT 额度"
            "是否按天折算，也没有提供逐日计算公式。因此不能据此推算首月应付金额或实际发放额度，"
            "建议以中国移动 APP 办理页面或官方客服的实时说明为准。"
        )

    # 3. 电话、语音通话与 MT 的关系
    if any(word in normalized_question for word in [
        "打电话", "语音通话", "拨打电话", "通话"
    ]):
        if any(word in normalized_question for word in [
            "移动token", "mt", "token"
        ]):
            return (
                "不能。**移动 Token（MT）用于AI服务的计量和消耗，"
                "不是语音通话的计费单位**。\n\n"
                "语音通话属于通信服务，与 AI 服务的 MT 计量不同，"
                "语音通话资费按原有通信套餐单独计费，"
                "移动 Token 不能用来抵扣语音通话。"
            )

    # 7. 手机话费抵扣：手册将MT定位为AI服务计量额度，不是通信话费。
    if "话费" in normalized_question and any(word in normalized_question for word in ["mt", "token", "移动token"]):
        return (
            "不能。根据《1030移动Token手册》，移动Token（MT）是用于 **AI服务计量和消费** 的额度，"
            "不是通信话费，也不是手机话费抵扣金。手册列出的用途包括AI应用会员兑换、"
            "应用内直接消耗和通过API Key调用MoMA大模型，并未列出抵扣手机话费的用途。"
        )

    # 8. 年龄未提供时不能确认学霸计划办理资格。
    if any(word in normalized_question for word in ["不方便提供年龄", "暂时不提供年龄"]) and any(
        word in normalized_question for word in ["学生", "学霸计划"]
    ):
        return (
            "暂时不能确认办理资格。根据手册，学霸计划面向高校学生，要求 **30岁以内**。"
            "你已说明自己是学生，但目前没有提供年龄，因此还需要核实年龄条件后才能判断；"
            "不能仅凭学生身份直接确认符合办理资格。"
        )

    # 9. MT结转、月底清零规则
    carryover_keywords = [
        "结转",
        "月底剩余",
        "月底没用完",
        "月底没有用完",
        "月底没花完",
        "月底没有花完",
        "月底用不完",
        "没花完还能留着",
        "下个月还能用",
        "下月还能用",
        "月底清零",
        "留到下个月",
        "留到下月",
        "留存到下个月",
        "留存到下月",
        "保留到下个月",
        "保留到下月",
        "延续到下个月",
        "延续到下月",
        "跨月保留",
        "次月继续用",
        "下月接着用",
        "下个月继续使用",
        "下月继续使用",
        "下个月还能继续用",
        "下月还能继续用",
        "剩到下个月",
        "剩到下月",
        "跨月使用",
        "跨月结转",
        "这个月剩下的",
        "本月剩余的mt",
        "剩余mt下个月"
    ]

    if any(word in normalized_question for word in carryover_keywords):
        return (
            "当月发放的 MT **月底自动清零，不可结转，也不会结转到下个月**，"
            "不能留到下个月继续使用。"
        )



    # 4. 已有套餐MT不足：给出明确月包档位和订购规则
    asks_mt_topup = (
        any(word in question for word in ["不够用", "不够", "用完", "补充MT", "补充 mt"])
        and any(word in question for word in ["已有套餐", "主套餐", "当月", "MT", "Token"])
    )
    if asks_mt_topup:
        return (
            "已有主套餐的用户当月MT不够用，可以叠加订购MobileAI加油包补充。"
            "加油包即订即用，超套即停。"
            "月包档位包括：10元/月含1400万MT、20元/月含2900万MT；"
            "其他档位还有5元/600万MT、40元/6000万MT、100元/1.65亿MT和200元/3.6亿MT。"
            "次包也可作为一次性应急补充，但手册中的计费单位标注待核验。"
        )

    # 5. 轻量任务节省MT：使用手册中的模型抵扣系数说明
    if any(word in question for word in ["更耐用", "省MT", "节省MT", "少消耗MT", "轻量任务"]):
        return (
            "日常轻量任务建议优先选择轻量模型。不同模型的抵扣系数不同，"
            "选择抵扣系数较低的模型，同样任务会消耗更少MT，因此更省MT、更耐用。"
            "手册示例：同样4万输入Token，DeepSeek-V4-Flash约消耗1.6万MT，"
            "GLM-5.3约消耗13.5万MT。以上为手册示例，不代表所有请求的固定扣费。"
        )

    # 6. 创作者场景导购：只介绍达人计划，不暗示已经开放办理
    creator_scene = (
        any(word in normalized_question for word in ["up主", "mcn", "自媒体", "创作者", "视频创作", "剪视频", "修图"])
        and any(word in question for word in ["适合", "推荐", "套餐", "怎么选"])
    )
    if creator_scene:
        return (
            "对于MCN签约UP主、视频创作者和修图创作者，可以重点了解MobileAI达人计划。"
            "手册列出的起步档为169元/月，包含5000万MT；另外还有199元/月含1亿MT、"
            "239元/月含1.7亿MT的档位。达人计划目前即将上线，具体以最终宣贯为准，"
            "暂不能视为已经开放办理。创作场景可关注剪映SVIP和醒图VIP等应用会员兑换方式；"
            "已有主套餐且当月MT不够时，可以了解MobileAI加油包用于补充MT。"
        )

    # 7. 达人计划上线状态
    if any(word in question for word in ["达人计划", "达人套餐"]):
        return (
            "根据《1030移动Token手册》，**达人计划目前标注为即将上线**，"
            "手册没有公布具体上线日期，具体以最终宣贯为准。\n\n"
            "手册列出的档位为：169元/月含5000万MT、"
            "199元/月含1亿MT、239元/月含1.7亿MT。"
            "目前只能介绍计划信息，不能视为已经开放办理。"
        )

    # 5. MT转赠规则：回答时补齐三不可
    if any(word in question for word in [
        "转赠", "转给别人", "赠送给别人", "送给同学"
    ]):
        return (
            "不可以。套内 MT **不可转赠、不可共享、不可结转**。"
            "当月发放的 MT 月底自动清零。"
        )

    # 6. MT共享规则：回答时补齐三不可
    if any(word in question for word in [
        "共享", "共用", "一起用"
    ]):
        return (
            "不可以。套内 MT **不可共享、不可转赠、不可结转**。"
            "当月发放的 MT 月底自动清零。"
        )


    # 8. 每月会员兑换数量：覆盖“最多能兑换几款”等自然表达。
    asks_monthly_membership_limit = (
        any(word in normalized_question for word in ["会员", "应用会员", "ai应用"])
        and any(word in normalized_question for word in ["每月", "每个月", "一个月", "月最多", "最多"])
        and any(word in normalized_question for word in ["兑换", "换几", "几款", "几个", "多少款", "多少个"])
    )
    if asks_monthly_membership_limit:
        return (
            f"根据手册规定，每人每月最多兑换 "
            f"{MAX_MONTHLY_MEMBERSHIPS} 款 AI 应用会员。"
        )

    # 9. 加油包兑换会员限制
    asks_membership_redemption = (
        "加油包" in question
        and ("会员" in question or "AI应用" in question or "应用会员" in question)
        and any(word in question for word in ["兑换", "换", "能不能", "可以吗"])
    )
    if asks_membership_redemption:
        if TOP_UP_RULES.get("can_redeem_membership") is False:
            return (
                "不可以。加油包仅供直接消耗，"
                "不能用于兑换 AI 应用会员。"
            )

    # 10. 人民币与 MT 换算
    conversion_pattern = (
        r"(\d+(?:\.\d+)?)\s*(?:元|块钱|块)"
        r".{0,12}"
        r"(?:等于多少MT|是多少MT|换算成多少MT|"
        r"兑换成多少MT|对应多少MT|折合多少MT|多少MT)"
    )
    conversion_match = re.search(
        conversion_pattern,
        question,
        flags=re.IGNORECASE
    )

    if conversion_match and not any(
        word in question for word in ["套餐", "学霸计划", "达人计划", "套餐档", "元档"]
    ):
        yuan = float(conversion_match.group(1))
        mt = convert_yuan_to_mt(yuan)
        return (
            "根据《1030移动Token手册》，1元等于100万MT。\n\n"
            f"{yuan:g}元等于{mt:,} MT。"
        )

    # 11. 学霸计划档位查询
    price_match = re.search(r"(\d+(?:\.\d+)?)\s*(?:元|块)", question)
    is_package_query = any(
        word in question
        for word in ["套餐", "档", "学霸计划", "达人计划"]
    )

    if price_match and is_package_query:
        price = float(price_match.group(1))

        for plan in STUDENT_PLANS:
            if float(plan["price"]) == price:
                if price == 59:
                    tiers = "；".join(
                        f"{item['price']}元/月：{item['mt']:,} MT/月"
                        for item in STUDENT_PLANS
                        if item.get("status") == "已上线"
                    )
                    return (
                        f"学霸计划59元档每月包含 {plan['mt']:,} MT。"
                        f"目前手册列出的三个档位为：{tiers}。"
                    )
                return (
                    f"{price:g}元档是 MobileAI 学霸计划，"
                    f"每月包含 {plan['mt']:,} MT，"
                    f"手册标注状态为{plan['status']}。"
                )

        return (
            f"目前没有查询到价格为{price:g}元的学霸计划档位。"
        )

    return None



def validate_generated_answer(answer: str):
    """
    检查模型生成的答案是否包含明显违反手册规则的表述。
    """

    if not answer or not answer.strip():

        return {
            "valid": False,
            "reason": "模型没有生成有效回答。"
        }

    normalized_answer = re.sub(r"\s+", "", answer)

    forbidden_patterns = [

        r"MT.{0,12}(?<!不)(?<!不可)可以转赠",
        r"MT.{0,12}(?<!不)(?<!不可)可转赠",

        r"MT.{0,12}(?<!不)(?<!不可)可以共享",
        r"MT.{0,12}(?<!不)(?<!不可)可共享",

        r"MT.{0,12}(?<!不)(?<!不可)可以结转",
        r"MT.{0,12}(?<!不)(?<!不可)可结转",

        r"加油包.{0,15}(?<!不)(?<!不能)(?<!不可)可以兑换.{0,10}会员",
        r"加油包.{0,15}(?<!不)(?<!不能)(?<!不可)可兑换.{0,10}会员",
    ]

    for pattern in forbidden_patterns:

        if re.search(pattern, normalized_answer):

            return {
                "valid": False,
                "reason": f"回答可能违反手册规则，命中检查项：{pattern}"
            }

    # 达人计划状态检查：只拦截明确宣称已经上线/开放办理的句子。
    creator_sentences = re.split(
        r"[。！？；\\n]",
        normalized_answer
    )
    for sentence in creator_sentences:
        if "达人计划" not in sentence and "达人套餐" not in sentence:
            continue
        explicit_live_claim = re.search(
            r"(?:达人计划|达人套餐).{0,35}(?:已上线|已经上线|正式上线|现已开放办理|可以办理)",
            sentence
        )
        if explicit_live_claim and not any(
            phrase in sentence for phrase in [
                "即将上线", "暂未上线", "尚未上线", "未上线",
                "暂未开放办理", "尚未开放办理", "不能办理", "不能视为"
            ]
        ):
            return {
                "valid": False,
                "reason": "达人计划被错误描述为已经上线或开放办理。"
            }

    return {
        "valid": True,
        "reason": "未发现已配置的关键规则冲突。"
    }


def safe_answer(answer: str):
    """
    对模型答案进行校验。
    """

    result = validate_generated_answer(answer)

    if result["valid"]:

        print("\n[Guardrail] 校验通过")
        return answer

    print("\n========== Guardrail拦截 ==========")
    print("拦截原因：", result["reason"])
    print("模型原始回答：")
    print(answer)
    print("==================================\n")

    return (
        "抱歉，当前生成的回答可能与移动 Token 手册中的明确规则冲突，"
        "为避免提供错误信息，暂时无法给出该回答。"
        "请以移动 Token 官方手册为准。"
    )


# ==========================================
# 本地测试
# ==========================================

if __name__ == "__main__":

    print("===== 一、人民币与MT换算测试 =====")

    conversion_questions = [
        "1元等于多少MT？",
        "100元等于多少MT？",
        "10块钱可以换算成多少MT？",
    ]

    for question in conversion_questions:

        print("\n用户问题：", question)

        print(
            "规则回答：",
            handle_rule_question(question)
        )

    print("\n===== 二、套餐查询测试 =====")

    package_questions = [
        "59元学霸计划包含多少MT？",
        "79元档有多少MT？",
        "99元套餐每月多少MT？",
        "1元等于多少MT？",
    ]

    for question in package_questions:

        print("\n用户问题：", question)

        print(
            "规则回答：",
            handle_rule_question(question)
        )

    print("\n===== 三、原有业务规则测试 =====")

    test_questions = [
        "我的MT可以转赠给朋友吗？",
        "MT可以和家人共享吗？",
        "月底没用完的MT能结转到下个月吗？",
        "每个月最多可以兑换几款AI应用会员？",
        "加油包可以兑换AI应用会员吗？",
        "达人计划现在能办理吗？",
    ]

    for question in test_questions:

        print("\n用户问题：", question)

        print(
            "规则回答：",
            handle_rule_question(question)
        )

    print("\n===== 四、MT换算函数测试 =====")

    for yuan in [1, 10, 59, 100]:

        print(
            f"{yuan}元 = "
            f"{convert_yuan_to_mt(yuan):,} MT"
        )
