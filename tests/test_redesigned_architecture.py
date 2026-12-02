from app.agents.conversation_state import merge_profile, extract_budget, extract_age
from app.agents.intent_router import classify_intent, deterministic_knowledge_answer

def test_budget_clarification_does_not_overwrite_age():
    previous = {"age": 25, "budget": 60, "user_type": "student"}
    extracted = {"age": None, "budget": None, "user_type": None, "updated_fields": []}
    merged = merge_profile(previous, extracted, "预算中的100指100元，不是年龄")
    assert merged["profile"]["age"] == 25
    assert merged["profile"]["budget"] == 100

def test_age_change_does_not_overwrite_budget():
    previous = {"age": 25, "budget": 60, "user_type": "student"}
    merged = merge_profile(previous, {"updated_fields": []}, "年龄改成28岁")
    assert merged["profile"]["age"] == 28
    assert merged["profile"]["budget"] == 60

def test_student_recommendation_routes_without_age():
    assert classify_intent("我是大一学生，预算60元，推荐套餐") == "recommend"

def test_membership_limit_routes_to_rule():
    assert classify_intent("每个月最多能兑换几款会员？") == "rule"

def test_cursor_routes_to_knowledge():
    assert classify_intent("怎么在Cursor配置API Key调用大模型？") == "qa"
    answer = deterministic_knowledge_answer("怎么在Cursor配置API Key调用大模型？")
    assert "API Key" in answer and "MoMA" in answer and "MT" in answer

def test_three_mt_usage_modes_are_deterministic():
    answer = deterministic_knowledge_answer("MT有哪些使用方式？")
    assert "自选池" in answer and "WorkBuddy" in answer and "API Key" in answer

def test_balance_query_synonyms_are_deterministic():
    answer = deterministic_knowledge_answer("中国移动用户在哪里查看自己的MT余额？")
    assert "中国移动 APP" in answer and "移动 Token 专区" in answer

def test_first_month_answer_does_not_claim_proration():
    answer = deterministic_knowledge_answer("新入网首月费用和额度如何计算？")
    assert "是否按天折算" in answer
    assert "均按天折算" not in answer


def test_budget_clarification_continues_recommendation():
    history = [{"role": "assistant", "content": "推荐结论：MobileAI学霸计划59元/月。"}]
    assert classify_intent("预算中的100指100元，不是年龄", history) == "recommend"

def test_monthly_membership_limit_synonym():
    from app.agents.guardrail import handle_rule_question
    answer = handle_rule_question("每个月最多能兑换几款会员？")
    assert answer is not None and "3" in answer
