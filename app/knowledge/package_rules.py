
"""
移动 Token 套餐与业务规则库
数据来源：《1030移动Token手册》
说明：
1. 套餐价格、MT额度和状态以官方手册为准。
2. 达人计划当前为即将上线，不作为可办理套餐推荐。
3. 次包计费单位在手册表格中存在待核验信息，不擅自推断。
"""

from copy import deepcopy


# ==========================================
# 1. 学霸计划
# ==========================================

STUDENT_PLANS = [
    {
        "name": "MobileAI 学霸计划",
        "plan_type": "main",
        "price": 59,
        "mt": 30_000_000,
        "age_limit": 30,
        "status": "已上线",
        "description": "适合高校学生",
    },
    {
        "name": "MobileAI 学霸计划",
        "plan_type": "main",
        "price": 79,
        "mt": 60_000_000,
        "age_limit": 30,
        "status": "已上线",
        "description": "适合高校学生",
    },
    {
        "name": "MobileAI 学霸计划",
        "plan_type": "main",
        "price": 99,
        "mt": 100_000_000,
        "age_limit": 30,
        "status": "已上线",
        "description": "适合高校学生",
    },
]


# ==========================================
# 2. 达人计划
# ==========================================

CREATOR_PLANS = [
    {
        "name": "MobileAI 达人计划",
        "plan_type": "main",
        "price": 169,
        "mt": 50_000_000,
        "status": "即将上线",
        "description": "适合内容创作者",
    },
    {
        "name": "MobileAI 达人计划",
        "plan_type": "main",
        "price": 199,
        "mt": 100_000_000,
        "status": "即将上线",
        "description": "适合内容创作者",
    },
    {
        "name": "MobileAI 达人计划",
        "plan_type": "main",
        "price": 239,
        "mt": 170_000_000,
        "status": "即将上线",
        "description": "适合内容创作者",
    },
]

CREATOR_PLAN_STATUS = "即将上线"


# ==========================================
# 3. 加油包月包
# ==========================================

MONTHLY_PACKAGES = [
    {
        "name": "加油包月包",
        "plan_type": "top_up",
        "package_type": "monthly",
        "price": 5,
        "mt": 6_000_000,
        "status": "手册列示（实际上线状态未注明）",
        "billing_unit_status": "明确",
    },
    {
        "name": "加油包月包",
        "plan_type": "top_up",
        "package_type": "monthly",
        "price": 10,
        "mt": 14_000_000,
        "status": "手册列示（实际上线状态未注明）",
        "billing_unit_status": "明确",
    },
    {
        "name": "加油包月包",
        "plan_type": "top_up",
        "package_type": "monthly",
        "price": 20,
        "mt": 29_000_000,
        "status": "手册列示（实际上线状态未注明）",
        "billing_unit_status": "明确",
    },
    {
        "name": "加油包月包",
        "plan_type": "top_up",
        "package_type": "monthly",
        "price": 40,
        "mt": 60_000_000,
        "status": "手册列示（实际上线状态未注明）",
        "billing_unit_status": "明确",
    },
    {
        "name": "加油包月包",
        "plan_type": "top_up",
        "package_type": "monthly",
        "price": 100,
        "mt": 165_000_000,
        "status": "手册列示（实际上线状态未注明）",
        "billing_unit_status": "明确",
    },
    {
        "name": "加油包月包",
        "plan_type": "top_up",
        "package_type": "monthly",
        "price": 200,
        "mt": 360_000_000,
        "status": "手册列示（实际上线状态未注明）",
        "billing_unit_status": "明确",
    },
]


# ==========================================
# 4. 加油包次包
# ==========================================

ONE_TIME_PACKAGES = [
    {
        "name": "加油包次包",
        "plan_type": "top_up",
        "package_type": "one_time",
        "price": 10,
        "mt": 12_000_000,
        "status": "手册列示（实际上线状态未注明）",
        "billing_unit_status": "待核验",
    },
    {
        "name": "加油包次包",
        "plan_type": "top_up",
        "package_type": "one_time",
        "price": 20,
        "mt": 27_000_000,
        "status": "手册列示（实际上线状态未注明）",
        "billing_unit_status": "待核验",
    },
    {
        "name": "加油包次包",
        "plan_type": "top_up",
        "package_type": "one_time",
        "price": 100,
        "mt": 150_000_000,
        "status": "手册列示（实际上线状态未注明）",
        "billing_unit_status": "待核验",
    },
]


# ==========================================
# 5. AI 应用会员兑换
# ==========================================

AI_MEMBERSHIPS = [
    {"name": "夸克AI", "mt": 25_000_000, "category": "学习搜索"},
    {"name": "千问办公", "mt": 25_000_000, "category": "办公"},
    {"name": "美图秀秀AI", "mt": 15_000_000, "category": "影像美化"},
    {"name": "醒图VIP", "mt": 50_000_000, "category": "AI修图"},
    {"name": "剪映SVIP", "mt": 60_000_000, "category": "视频创作"},
    {"name": "百度文库AI", "mt": 30_000_000, "category": "文档资料"},
    {"name": "WPS大会员", "mt": 40_000_000, "category": "智能办公"},
    {"name": "智谱清言", "mt": 80_000_000, "category": "全能助手"},
    {"name": "即梦AI", "mt": 80_000_000, "category": "AI生图生视频"},
]


# ==========================================
# 6. 核心业务规则
# ==========================================

MT_PER_YUAN = 1_000_000

MAX_MONTHLY_MEMBERSHIPS = 3

STUDENT_AGE_LIMIT = 30

MT_RULES = {
    "transferable": False,
    "shareable": False,
    "carryover": False,
    "expire_at_month_end": True,
}

TOP_UP_RULES = {
    "can_redeem_membership": False,
    "usage": "仅供直接消耗",
    "available_for_all_main_plans": True,
    "over_limit": "超套即停",
    "effective_time": "即订即用",
}


def convert_yuan_to_mt(yuan):
    """按照1元=100万MT换算。"""
    if isinstance(yuan, bool) or not isinstance(yuan, (int, float)):
        raise TypeError("金额必须是数字")

    if yuan < 0:
        raise ValueError("金额不能小于0")

    return int(yuan * MT_PER_YUAN)


# ==========================================
# 7. 套餐查询函数
# ==========================================

def get_all_plans():
    """获取全部主套餐和加油包，返回副本。"""
    return deepcopy(
        STUDENT_PLANS
        + CREATOR_PLANS
        + MONTHLY_PACKAGES
        + ONE_TIME_PACKAGES
    )


def get_main_plans():
    """获取主套餐，不包含加油包。"""
    return deepcopy(STUDENT_PLANS + CREATOR_PLANS)


def get_available_main_plans():
    """获取当前已上线的主套餐。"""
    return [
        plan
        for plan in get_main_plans()
        if plan["status"] == "已上线"
    ]


def get_plans_by_budget(budget):
    """
    兼容旧函数：查询预算范围内的全部套餐。
    注意：该函数包含主套餐和加油包。
    实际推荐主套餐时应使用 get_student_plans_by_budget。
    """
    if budget is None:
        return get_all_plans()

    if budget < 0:
        raise ValueError("预算不能小于0")

    return [
        plan
        for plan in get_all_plans()
        if plan["price"] <= budget
    ]


def get_student_plans():
    """获取学霸计划副本。"""
    return deepcopy(STUDENT_PLANS)


def get_student_plans_by_budget(budget=None):
    """获取预算范围内已上线的学霸计划。"""
    plans = [
        plan
        for plan in STUDENT_PLANS
        if plan["status"] == "已上线"
    ]

    if budget is not None:
        if budget < 0:
            raise ValueError("预算不能小于0")

        plans = [
            plan for plan in plans
            if plan["price"] <= budget
        ]

    return deepcopy(plans)


def get_creator_plans():
    """获取达人计划副本，仅用于介绍当前套餐信息。"""
    return deepcopy(CREATOR_PLANS)


def get_top_up_packages():
    """获取全部加油包副本。"""
    return deepcopy(MONTHLY_PACKAGES + ONE_TIME_PACKAGES)


def get_membership_by_name(name):
    """根据名称查询AI应用会员。"""
    if not name:
        return []

    return deepcopy([
        item
        for item in AI_MEMBERSHIPS
        if name in item["name"]
    ])


# ==========================================
# 8. 业务规则判断函数
# ==========================================

def check_student_eligibility(age):
    """检查是否符合手册所述的30岁以内条件。"""
    if age is None:
        return None

    if isinstance(age, bool) or not isinstance(age, int):
        raise TypeError("年龄必须是整数")

    if age < 0:
        raise ValueError("年龄不能小于0")

    return age <= STUDENT_AGE_LIMIT


def check_membership_limit(current_count):
    """检查本月是否还能兑换AI应用会员。"""
    if isinstance(current_count, bool) or not isinstance(current_count, int):
        raise TypeError("已兑换数量必须是整数")

    if current_count < 0:
        raise ValueError("已兑换数量不能小于0")

    return current_count < MAX_MONTHLY_MEMBERSHIPS


def check_mt_transfer():
    """检查MT是否允许转赠。"""
    return MT_RULES["transferable"]


def check_mt_sharing():
    """检查MT是否允许共享。"""
    return MT_RULES["shareable"]


def check_mt_carryover():
    """检查MT是否允许结转。"""
    return MT_RULES["carryover"]


def check_top_up_membership():
    """检查加油包能否兑换AI应用会员。"""
    return TOP_UP_RULES["can_redeem_membership"]


def check_creator_plan():
    """获取达人计划当前状态。"""
    return CREATOR_PLAN_STATUS


# ==========================================
# 9. 本地测试入口
# ==========================================

if __name__ == "__main__":
    print("===== 学霸计划 =====")
    for plan in get_student_plans():
        print(f"{plan['price']}元/月 | {plan['mt']:,} MT/月")

    print("\n===== 达人计划 =====")
    for plan in get_creator_plans():
        print(
            f"{plan['price']}元/月 | "
            f"{plan['mt']:,} MT/月 | "
            f"{plan['status']}"
        )

    print("\n===== 预算100元以内的学霸计划 =====")
    for plan in get_student_plans_by_budget(100):
        print(plan)

    print("\n===== 加油包次包计费单位 =====")
    for plan in ONE_TIME_PACKAGES:
        print(
            f"{plan['price']}元 | {plan['mt']:,} MT | "
            f"单位状态：{plan['billing_unit_status']}"
        )

    print("\n===== 业务规则测试 =====")
    print("25岁符合条件：", check_student_eligibility(25))
    print("35岁符合条件：", check_student_eligibility(35))
    print("年龄未提供：", check_student_eligibility(None))
    print("本月已兑换2款，还能兑换：", check_membership_limit(2))
    print("本月已兑换3款，还能兑换：", check_membership_limit(3))
    print("MT允许转赠：", check_mt_transfer())
    print("MT允许共享：", check_mt_sharing())
    print("MT允许结转：", check_mt_carryover())
    print("加油包能否兑换会员：", check_top_up_membership())
    print("达人计划状态：", check_creator_plan())
