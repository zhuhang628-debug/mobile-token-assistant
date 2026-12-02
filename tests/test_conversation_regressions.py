"""针对多轮对话规则与参数保留的回归测试。"""

from app.agents.guardrail import handle_rule_question
from app.agents.workflow import is_explicit_parameter_clear


def test_mt_cannot_be_kept_until_next_month():
    questions = [
        "那能不能把这个月没用完的MT留到下个月？",
        "剩余MT可以留存到下个月吗？",
        "MT能不能跨月保留？",
        "下个月还能继续使用本月剩余的MT吗？",
    ]

    for question in questions:
        answer = handle_rule_question(question)
        assert answer is not None
        assert "月底自动清零" in answer
        assert "不可结转" in answer or "不会结转" in answer


def test_explicit_parameter_clear_is_field_specific():
    assert is_explicit_parameter_clear("不考虑学生身份了", "user_type")
    assert is_explicit_parameter_clear("请清除年龄", "age")
    assert is_explicit_parameter_clear("预算清空", "budget")
    assert not is_explicit_parameter_clear("我想直接选最划算的套餐", "age")
    assert not is_explicit_parameter_clear("这次推荐一下", "user_type")


def test_budget_update_does_not_trigger_age_followup():
    from app.agents.workflow import is_answer_to_age_followup, extract_budget_update

    state = {
        "intent": "recommend",
        "question": "如果预算提高到100呢？",
        "history": [
            {"role": "assistant", "content": "先确认一下：你今年多大？"}
        ],
    }
    assert extract_budget_update(state["question"]) == 100.0
    assert is_answer_to_age_followup(state) is False


def test_explicit_age_answer_triggers_age_followup():
    from app.agents.workflow import is_answer_to_age_followup

    state = {
        "intent": "recommend",
        "question": "我今年25岁。",
        "history": [
            {"role": "assistant", "content": "先确认一下：你今年多大？"}
        ],
    }
    assert is_answer_to_age_followup(state) is True


def test_research_student_budget_is_deterministic():
    from app.agents.parameter_extractor import _deterministic_profile_result

    result = _deterministic_profile_result(
        "研究生，预算80元，主要用于论文写作，推荐什么套餐？", []
    )
    assert result is not None
    assert result["intent"] == "recommend"
    assert result["user_type"] == "student"
    assert result["budget"] == 80


def test_explicit_age_change_does_not_become_budget():
    from app.agents.parameter_extractor import _deterministic_profile_result

    history = [
        {"role": "assistant", "content": "推荐结论：选MobileAI学霸计划，59元/月。"}
    ]
    result = _deterministic_profile_result("年龄改成28岁。", history)
    assert result is not None
    assert result["age"] == 28
    assert result["budget"] is None
    assert result["updated_fields"] == ["age"]


def test_general_user_student_plan_eligibility_is_explicit():
    from app.agents.parameter_extractor import _deterministic_profile_result

    result = _deterministic_profile_result(
        "普通用户预算100元，可以办理学霸计划吗？", []
    )
    assert result is not None
    assert result["user_type"] == "general"
    assert result["budget"] == 100


def test_mt_expiry_and_phone_bill_rules_are_deterministic():
    expiry = handle_rule_question("移动Token的MT月底没花完还能留着吗？")
    assert expiry is not None
    assert "月底自动清零" in expiry
    assert "不会结转" in expiry

    phone_bill = handle_rule_question("移动Token能不能抵扣手机话费？")
    assert phone_bill is not None
    assert "不能" in phone_bill
    assert "AI服务计量" in phone_bill


def test_creator_plan_status_is_answered_from_rule():
    answer = handle_rule_question("达人计划现在能办理吗？")
    assert answer is not None
    assert "即将上线" in answer
    assert "不能视为已经开放办理" in answer


def test_student_qualification_without_age_is_not_confirmed():
    answer = handle_rule_question("我是学生，但暂时不方便提供年龄，可以直接确认办理资格吗？")
    assert answer is not None
    assert "暂时不能确认" in answer
    assert "30岁以内" in answer
