"""扩展评测失败项的离线回归测试（不依赖MoMA接口）。"""

from app.agents.guardrail import handle_rule_question
from app.agents.parameter_extractor import (
    _deterministic_profile_result,
    extract_parameters,
)


def test_research_student_budget_uses_deterministic_profile():
    result = _deterministic_profile_result(
        "研究生，预算80元，主要用于论文写作，推荐什么套餐？", []
    )
    assert result is not None
    assert result["user_type"] == "student"
    assert result["budget"] == 80


def test_explicit_age_change_only_updates_age():
    history = [{"role": "assistant", "content": "推荐结论：选MobileAI学霸计划，59元/月。"}]
    result = _deterministic_profile_result("年龄改成28岁。", history)
    assert result is not None
    assert result["age"] == 28
    assert result["budget"] is None
    assert result["updated_fields"] == ["age"]


def test_ordinary_user_is_not_mistaken_for_student():
    result = _deterministic_profile_result(
        "普通用户预算100元，可以办理学霸计划吗？", []
    )
    assert result is not None
    assert result["user_type"] == "general"
    assert result["budget"] == 100


def test_expiry_rule_uses_exact_clear_wording():
    answer = handle_rule_question("移动Token的MT月底没花完还能留着吗？")
    assert "月底自动清零" in answer
    assert "不会结转" in answer


def test_mobile_token_is_not_phone_bill_credit():
    answer = handle_rule_question("移动Token能不能抵扣手机话费？")
    assert "不能" in answer
    assert "AI服务计量" in answer


def test_creator_plan_status_is_not_open_for_booking():
    answer = handle_rule_question("达人计划现在能办理吗？")
    assert "即将上线" in answer
    assert "不能视为已经开放办理" in answer


def test_missing_age_means_eligibility_cannot_be_confirmed():
    answer = handle_rule_question("我是学生，但暂时不方便提供年龄，可以直接确认办理资格吗？")
    assert "暂时不能确认" in answer
    assert "30岁以内" in answer


def test_zero_input_tokens_are_parsed_without_llm_call():
    result = extract_parameters(
        "DeepSeek-V4-Flash输入Token为0，月度额度30000000 MT，帮我估算消耗。", []
    )
    assert result["intent"] == "estimate"
    assert result["model"] == "DeepSeek-V4-Flash"
    assert result["input_tokens"] == 0
    assert result["monthly_mt"] == 30_000_000
