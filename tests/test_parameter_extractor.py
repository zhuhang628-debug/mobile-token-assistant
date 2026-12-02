
from app.agents.parameter_extractor import extract_parameters


def test_single_questions():

    questions = [
        "我是25岁的大学生，预算100元，推荐套餐。",
        "79元档有多少MT？",
        "我想了解99元套餐。",
        "我最多能花100元，有什么套餐？",
        "DeepSeek-V4-Flash输入10万Token需要多少MT？",
        "MT可以结转到下个月吗？",
        "移动Token有哪些AI应用可以使用？"
    ]

    for question in questions:

        print("\n用户：", question)

        result = extract_parameters(question)

        print("理解结果：", result)


def test_multi_turn():

    history = [
        {
            "role": "user",
            "content": "我是25岁的大学生，预算60元，推荐套餐。"
        },
        {
            "role": "assistant",
            "content": "为你推荐59元学霸计划。"
        }
    ]

    questions = [
        "预算提高到100块呢？",
        "如果只花50元呢？",
        "那79元档呢？"
    ]

    for question in questions:

        print("\n当前问题：", question)

        result = extract_parameters(
            question=question,
            history=history
        )

        print("理解结果：", result)

        # 模拟将本轮用户问题加入历史
        history.append({
            "role": "user",
            "content": question
        })

        history.append({
            "role": "assistant",
            "content": str(result)
        })


if __name__ == "__main__":

    print("========== 单轮意图识别测试 ==========")

    test_single_questions()

    print("\n========== 多轮参数理解测试 ==========")

    test_multi_turn()


def test_student_budget_age_profile_is_extracted_without_llm(monkeypatch):
    """完整画像应由本地规则稳定提取，不依赖模型接口。"""
    import app.agents.parameter_extractor as extractor

    def fail_if_called(*args, **kwargs):
        raise AssertionError("完整画像不应调用MoMA")

    monkeypatch.setattr(extractor, "chat", fail_if_called)

    result = extractor.extract_parameters(
        "我是大学生，每月预算60元，我今年25岁"
    )

    assert result["intent"] == "recommend"
    assert result["user_type"] == "student"
    assert result["budget"] == 60
    assert result["age"] == 25
    assert {"age", "budget", "user_type"}.issubset(set(result["updated_fields"]))


def test_unitless_budget_update_is_not_age():
    from app.agents.workflow import extract_budget_update, is_answer_to_age_followup

    assert extract_budget_update("如果预算提高到100呢？") == 100.0

    state = {
        "intent": "recommend",
        "question": "如果预算提高到100呢？",
        "history": [
            {"role": "assistant", "content": "推荐结论：你符合年龄条件。"}
        ],
    }
    assert is_answer_to_age_followup(state) is False


def test_budget_only_recommendation_does_not_call_llm(monkeypatch):
    """只提供预算的套餐咨询也进入确定性推荐流程，不因模型故障变成通用失败。"""
    import app.agents.parameter_extractor as extractor

    def fail_if_called(*args, **kwargs):
        raise AssertionError("预算型套餐咨询不应依赖MoMA识别")

    monkeypatch.setattr(extractor, "chat", fail_if_called)
    result = extractor.extract_parameters("我的预算是50元，推荐一个移动Token套餐。")

    assert result["intent"] == "recommend"
    assert result["budget"] == 50
    assert result["user_type"] is None
    assert "budget" in result["updated_fields"]


def test_age_change_is_not_parsed_as_budget_update():
    from app.agents.workflow import extract_budget_update, is_answer_to_age_followup

    question = "年龄改成28岁。"
    assert extract_budget_update(question) is None

    state = {
        "intent": "recommend",
        "question": question,
        "history": [
            {"role": "assistant", "content": "推荐结论：你符合年龄条件，可以选择99元学霸计划。"}
        ],
    }
    assert is_answer_to_age_followup(state) is True


def test_age_30_eligibility_requires_student_identity():
    from app.agents.recommend_agent import recommend_plan

    result = recommend_plan(
        question="我今年30岁，可以办理学霸计划吗？",
        age=30,
        budget=None,
        user_type=None,
    )
    answer = result["answer"]

    assert "30岁以内" in answer
    assert "高校学生" in answer
    assert "可以办理" in answer
    assert "请再确认" in answer


def test_two_models_and_four_wan_tokens_are_extracted_without_llm(monkeypatch):
    import app.agents.parameter_extractor as extractor

    def fail_if_called(*args, **kwargs):
        raise AssertionError("明确模型估算问题不应调用MoMA识别")

    monkeypatch.setattr(extractor, "chat", fail_if_called)
    result = extractor.extract_parameters(
        "同样4万Token输入，DeepSeek-V4-Flash和GLM-5.3分别约扣多少MT？"
    )

    assert result["intent"] == "estimate"
    assert result["model"] == "DeepSeek-V4-Flash,GLM-5.3"
    assert result["input_tokens"] == 40000
    assert result["need_clarification"] is False
