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
