"""针对评测集 Q05/Q17/Q09/Q16 的独立回归测试。"""

import pytest

from app.agents.intent_router import classify_intent


CASES = {
    "Q05": "1 元等于多少 MT？",
    "Q17": "日常以轻量任务为主，如何让 MT 更耐用？",
    "Q09": "新入网首月费用和额度如何计算？",
    "Q16": "计算机专业学生想在 Cursor 等工具里调大模型，应该怎么使用移动 Token？",
}


@pytest.fixture
def forbid_moma(monkeypatch):
    """这些固定知识问答不应调用 MoMA 参数提取接口。"""
    import app.agents.parameter_extractor as extractor

    def fail_if_called(*args, **kwargs):
        raise AssertionError("固定知识问答不应调用 MoMA 参数提取接口")

    monkeypatch.setattr(extractor, "chat", fail_if_called)


def _assert_qa_pipeline(question: str, llm_intent: str, expected_phrases: tuple[str, ...], forbid_moma):
    from app.agents.parameter_extractor import extract_parameters
    from app.agents.intent_router import deterministic_knowledge_answer

    # 不论 LLM 原始分类是什么，确定性知识答案都必须稳定路由到 QA。
    assert classify_intent(question, llm_intent=llm_intent) == "qa"

    params = extract_parameters(question)
    assert params["intent"] == "qa"
    assert params["need_clarification"] is False
    assert params["clarification_question"] is None

    # rag_node 使用的正是该确定性答案函数；这里直接验证其最终知识答案，
    # 避免单元测试加载整套 LangGraph/向量库运行环境。
    answer = deterministic_knowledge_answer(question)
    assert answer is not None
    for phrase in expected_phrases:
        assert phrase in answer


def test_q05_currency_to_mt_conversion_regression(forbid_moma):
    _assert_qa_pipeline(CASES["Q05"], "package_query", ("1元 = 100万MT", "1,000,000 MT"), forbid_moma)


def test_q17_lightweight_model_mt_saving_regression(forbid_moma):
    _assert_qa_pipeline(CASES["Q17"], "clarify", ("轻量模型", "抵扣系数", "1.6万MT", "13.5万MT"), forbid_moma)


def test_q09_new_user_first_month_policy_regression(forbid_moma):
    _assert_qa_pipeline(CASES["Q09"], "rule", ("没有明确说明", "不能据此推算", "官方客服"), forbid_moma)


def test_q16_cursor_moma_api_key_usage_regression(forbid_moma):
    _assert_qa_pipeline(CASES["Q16"], "clarify", ("Cursor", "API Key", "不是 MT 本身", "MoMA"), forbid_moma)
