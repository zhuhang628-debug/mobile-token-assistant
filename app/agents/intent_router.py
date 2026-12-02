"""确定性优先的意图路由。模型分类只作为兜底，不负责覆盖明确业务规则。"""
from __future__ import annotations
import re

def _norm(text: str) -> str:
    return re.sub(r"\s+", "", (text or "")).lower()

def _history_text(history: list | None) -> str:
    return " ".join(
        str(x.get("content", "")) for x in (history or [])[-8:]
        if isinstance(x, dict)
    )

def classify_intent(question: str, history: list | None = None, llm_intent: str | None = None) -> str:
    q = _norm(question)
    h = _norm(_history_text(history))

    # 1. 当前轮明显是预算/年龄追问，延续历史套餐推荐
    if any(x in h for x in ("学霸计划", "套餐推荐", "推荐结论")):
        if re.search(r"(预算|提高到|增加到|调整到|改成).{0,8}\d+(?:\.\d+)?(?:元|块)?", q):
            return "recommend"
        if re.search(r"(?:我今年|年龄|改成|调整为)\d{1,3}岁", q):
            return "recommend"
        if re.fullmatch(r"\d{1,3}(?:岁)?", q) and any(x in h for x in ("你今年多大", "年龄", "几岁")):
            return "recommend"

    # 2. 货币与MT换算属于知识问答，不是套餐档位查询。
    # 必须放在具体价格档位识别之前，避免“1元等于多少MT”被误路由。
    if any(x in q for x in ("等于多少mt", "兑换多少mt", "换算成mt", "折合多少mt")):
        return "qa"

    # 3. 通信功能边界属于知识问答，不能误判为需要澄清。
    if any(x in q for x in ("打电话", "打手机", "拨打电话", "发短信", "通话")) and any(
        x in q for x in ("移动token", "mt", "token")
    ):
        return "qa"

    # 4. 明确估算任务
    has_model = any(x in q for x in ("deepseek", "glm-", "glm"))
    has_tokens = any(x in q for x in ("token", "tokens"))
    if has_model and has_tokens and any(x in q for x in ("多少mt", "消耗", "估算", "需要多少", "扣多少")):
        return "estimate"

    # 3. 明确推荐任务
    if any(x in q for x in ("推荐", "怎么选", "适合什么套餐", "适合办理什么", "帮我选")):
        if any(x in q for x in ("学生", "大学生", "研究生", "预算", "套餐", "学习", "论文", "办公")):
            return "recommend"

    # 4. 明确具体档位查询：区分“预算”与“查询价格”
    if re.search(r"\d+(?:\.\d+)?元", q) and any(x in q for x in ("多少mt", "包含多少", "有多少mt", "什么权益", "套餐档")):
        if not any(x in q for x in ("预算", "推荐", "怎么选")):
            return "package_query"

    # 5. 固定业务规则
    rule_groups = (
        ("三不可", "转赠", "共享", "结转", "月底清零", "月底没用完", "月底没有用完", "月底用不完"),
        ("每月最多兑换", "每个月最多兑换", "兑换几款会员", "兑换几个会员", "会员兑换数量"),
        ("加油包", "能抵扣话费", "抵扣手机话费", "达人计划现在能办理"),
    )
    if any(term in q for group in rule_groups for term in group):
        return "rule"
    if any(x in q for x in ("每月", "每个月", "一个月")) and any(x in q for x in ("会员", "兑换")) and any(x in q for x in ("几款", "几个", "多少")):
        return "rule"

    # 6. 特定知识问答路由
    knowledge_groups = (
        ("余额", "余量", "剩余额度", "查询mt", "查询token"),
        ("使用方式", "怎么使用", "如何使用", "有哪些用途", "mt有哪些"),
        ("cursor", "api key", "apikey", "ide", "调用大模型"),
        ("新入网", "首月", "按天折算"),
        ("api key是不是mt", "api key是mt吗"),
    )
    if any(term in q for group in knowledge_groups for term in group):
        return "qa"

    # 7. 多轮省略主语：根据上下文继承主题
    if any(x in q for x in ("那月底", "那这个月", "用不完会怎样", "那还能留着吗")) and any(x in h for x in ("mt", "token", "套餐")):
        return "rule"

    # 8. 只要已有确定性知识答案，就固定进入 QA；意图识别模型不得覆盖。
    # 与 deterministic_knowledge_answer 共用规则，避免路由规则和答案规则分叉。
    if deterministic_knowledge_answer(question) is not None:
        return "qa"

    # 9. 最后才接受模型分类；非法或空结果回退为qa而非无条件clarify
    allowed = {"recommend", "package_query", "estimate", "rule", "qa", "clarify"}
    return llm_intent if llm_intent in allowed else "qa"

def deterministic_knowledge_answer(question: str) -> str | None:
    """对手册中结构明确的高频问题提供稳定答案；不补造未证实业务事实。"""
    q = _norm(question)

    # 货币与MT的统一换算关系（手册第9页）。
    if any(x in q for x in ("等于多少mt", "兑换多少mt", "换算成mt", "折合多少mt")):
        amount = re.search(r"(\d+(?:\.\d+)?)元", q)
        if amount:
            value = float(amount.group(1))
            mt = int(value * 1_000_000)
            return f"根据《移动Token手册》，1元 = 100万MT。因此，{amount.group(1)}元 = {mt:,} MT。"
        return "根据《移动Token手册》，1元 = 100万MT。"

    # MT是AI服务计量单位，不是通信业务资源，不能用于拨打电话。
    if any(x in q for x in ("打电话", "打手机", "拨打电话", "发短信", "通话")) and any(
        x in q for x in ("移动token", "mt", "token")
    ):
        return (
            "不能。移动 Token（MT）是AI服务的计量单位，主要用于兑换AI应用会员、"
            "WorkBuddy应用内消费，以及通过API Key调用MoMA大模型；不能用来拨打电话或发送短信。"
            "电话、短信等通信服务不属于MT的使用范围，语音通话资费按原有通信套餐单独计费（另行计费）。"
        )

    # 手册第10页给出了不同模型的抵扣系数示例，可直接回答轻量任务的节省建议。
    if any(x in q for x in ("轻量任务", "轻量模型", "mt更耐用", "mt更省", "节省mt")):
        return (
            "如果日常以轻量任务为主，建议优先选择轻量模型，避免不必要地使用高成本模型。"
            "不同模型的算力成本不同，抵扣系数也不同，实际扣减量 = Token消耗量 × 模型抵扣系数。"
            "手册给出的同一次4万Token输入示例中，DeepSeek-V4-Flash约扣1.6万MT，"
            "GLM-5.3约扣13.5万MT。因此，在满足任务效果的前提下选择抵扣系数较低的轻量模型，"
            "并控制输入内容长度，同样任务扣MT更少、整体消耗更少MT，因此更省MT、更耐用。"
        )

    if any(x in q for x in ("年龄限制", "年龄要求", "多少岁", "几岁")) and any(
        x in q for x in ("学霸计划", "学生套餐")
    ):
        return "有年龄限制。根据《移动Token手册》，MobileAI学霸计划面向高校学生，要求年龄在30岁以内。"

    if any(x in q for x in ("cursor", "api key", "apikey", "ide")) and any(x in q for x in ("怎么用", "如何用", "怎么配置", "调用", "接入", "使用")):
        return (
            "如果你想在 Cursor 等开发工具中调用移动 Token 的大模型服务，可以按以下流程操作：\n\n"
            "1. 在中国移动 APP 的移动 Token 专区了解并开通相关服务。\n"
            "2. 按 MoMA 平台提供的流程获取 API Key。API Key 是调用鉴权凭证，不是 MT 本身。\n"
            "3. 在 Cursor 等支持自定义模型服务的工具中，按照工具要求配置 API 地址、模型名称和 API Key。\n"
            "4. 调用 MoMA 平台当前支持的大模型，实际消耗的是账户中的 MT。\n\n"
            "手册列举的模型示例包括 DeepSeek-V4-Flash、GLM-5.3；具体模型、接口地址和配置字段以 MoMA 平台当前文档为准。"
        )

    if any(x in q for x in ("使用方式", "怎么使用", "如何使用", "有哪些用途", "mt有哪些")):
        return (
            "根据《1030移动Token手册》，MT主要有三种使用方式：\n\n"
            "1. **AI应用服务自选池**：使用 MT 兑换 AI 应用会员。\n"
            "2. **WorkBuddy 联名版**：在应用内直接消耗 MT。\n"
            "3. **API Key 调用 MoMA 大模型**：将 API Key 配置到支持的工具中，调用 MoMA 平台模型并消耗账户 MT。\n\n"
            "具体可用应用、模型及服务以移动 Token 专区和 MoMA 平台当前展示为准。"
        )

    if any(x in q for x in ("余额", "余量", "剩余额度")) and any(x in q for x in ("mt", "token", "移动token")):
        return (
            "可以在**中国移动 APP → 移动 Token 专区**查询 MT 余量。"
            "也可以在手机端掌厅搜索“token”进入专区，再查看“我的 Token 账户”。"
        )

    if ("新入网" in q or "首月" in q) and any(x in q for x in ("费用", "额度", "折算", "怎么算", "如何计算")):
        return (
            "目前提供的《移动Token手册》没有明确说明新入网首月费用、通信资源和 MT 额度是否按天折算，"
            "也没有提供逐日计算公式。因此不能据此推算首月应付金额或实际发放额度，"
            "建议以中国移动 APP 办理页面或官方客服的实时说明为准。"
        )
    return None
