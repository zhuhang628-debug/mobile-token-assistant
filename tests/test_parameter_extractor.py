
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
