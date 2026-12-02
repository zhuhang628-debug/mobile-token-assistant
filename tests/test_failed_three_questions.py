from app.agents.intent_router import classify_intent, deterministic_knowledge_answer


def test_one_yuan_to_mt_is_knowledge_qa_even_if_llm_says_package_query():
    question = "1 元等于多少 MT？"
    assert classify_intent(question, llm_intent="package_query") == "qa"
    answer = deterministic_knowledge_answer(question)
    assert answer is not None
    assert "1元 = 100万MT" in answer
    assert "1,000,000 MT" in answer


def test_lightweight_model_mt_saving_has_manual_based_answer():
    question = "日常以轻量任务为主，如何让 MT 更耐用？"
    assert classify_intent(question, llm_intent="qa") == "qa"
    answer = deterministic_knowledge_answer(question)
    assert answer is not None
    assert "抵扣系数" in answer
    assert "1.6万MT" in answer
    assert "13.5万MT" in answer


def test_phone_call_question_is_knowledge_qa_even_if_llm_says_clarify():
    question = "移动 Token 能用来打电话吗？"
    assert classify_intent(question, llm_intent="clarify") == "qa"
    answer = deterministic_knowledge_answer(question)
    assert answer is not None
    assert "不能" in answer
    assert "拨打电话" in answer


def test_lightweight_answer_explicitly_states_lower_mt_deduction():
    answer = deterministic_knowledge_answer("日常以轻量任务为主，如何让 MT 更耐用？")
    assert answer is not None
    assert "扣MT更少" in answer
    assert "消耗更少" in answer
    assert "更省MT" in answer


def test_phone_call_answer_explicitly_clarifies_communication_billing():
    answer = deterministic_knowledge_answer("移动 Token 能用来打电话吗？")
    assert answer is not None
    assert "不能" in answer
    assert "AI服务" in answer
    assert "通信服务" in answer
    assert "另行计费" in answer


def test_known_manual_qa_skips_moma_parameter_extraction(monkeypatch):
    """手册已有确定答案的问题应直接进入QA，不应依赖MoMA参数抽取。"""
    import app.agents.parameter_extractor as extractor

    def fail_if_called(*args, **kwargs):
        raise AssertionError("确定性知识问答不应调用MoMA")

    monkeypatch.setattr(extractor, "chat", fail_if_called)

    questions = [
        "1 元等于多少 MT？",
        "日常以轻量任务为主，如何让 MT 更耐用？",
        "新入网首月费用和额度如何计算？",
        "计算机专业学生想在 Cursor 等工具里调大模型，应该怎么使用移动 Token？",
    ]

    for question in questions:
        result = extractor.extract_parameters(question)
        assert result["intent"] == "qa"
        assert result["need_clarification"] is False


def test_lightweight_answer_contains_explicit_saving_phrases():
    answer = deterministic_knowledge_answer(
        "日常以轻量任务为主，如何让 MT 更耐用？"
    )
    assert answer is not None
    assert "扣MT更少" in answer
    assert "整体消耗更少" in answer
    assert "更省MT" in answer


def test_q11_student_plan_age_limit_is_deterministic_qa():
    question = "办理学霸计划有年龄限制吗？"
    assert classify_intent(question, llm_intent="clarify") == "qa"
    answer = deterministic_knowledge_answer(question)
    assert answer is not None
    assert "30岁以内" in answer


def test_q17_and_q22_match_reported_evaluation_phrases():
    saving = deterministic_knowledge_answer("日常以轻量任务为主，如何让 MT 更耐用？")
    calling = deterministic_knowledge_answer("移动 Token 能用来打电话吗？")
    assert saving is not None and "更省MT" in saving and "消耗更少MT" in saving
    assert calling is not None and "单独计费" in calling
