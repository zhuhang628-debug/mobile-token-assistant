def test_moma_failure_uses_python_fallback(monkeypatch):
    import app.agents.recommend_agent as agent

    def fail_chat(*args, **kwargs):
        raise ValueError("simulated invalid JSON response")

    monkeypatch.setattr(agent, "chat", fail_chat)
    monkeypatch.setattr(agent, "retrieve_knowledge", lambda *args, **kwargs: [])

    result = agent.generate_recommendation(
        question="如果预算提高到100呢？",
        scenario="student",
        age=25,
        budget=100,
        eligibility="用户年龄符合学霸计划年龄条件。",
        candidate_information="Python筛选后的学生套餐",
        top_up_information="",
        plans=[
            {"name": "MobileAI学霸计划", "price": 59, "mt": 30000000, "status": "已上线", "description": "学生"},
            {"name": "MobileAI学霸计划", "price": 79, "mt": 60000000, "status": "已上线", "description": "学生"},
            {"name": "MobileAI学霸计划", "price": 99, "mt": 100000000, "status": "已上线", "description": "学生"},
        ],
        extra_instruction="",
    )
    assert "模型生成服务暂时不可用" in result["answer"]
    assert "99元/月" in result["answer"]
    assert len(result["plans"]) == 3


def test_age_ineligible_fallback_does_not_recommend_student_plan():
    from app.agents.recommend_agent import build_deterministic_recommendation

    answer = build_deterministic_recommendation(
        eligibility="用户年龄不符合学霸计划年龄条件。",
        budget=100,
        plans=[],
    )
    assert "没有经过资格确认" in answer
    assert "99元/月" not in answer
