
from app.rag.retriever import retrieve_knowledge, build_context
from app.core.moma_client import chat


SYSTEM_PROMPT = """
你是中国移动移动Token智能导购助手。

你的任务是根据提供的《移动Token手册》知识片段回答用户问题。

必须遵守以下规则：

1. 只能依据提供的知识片段回答，不得使用外部知识补充事实。
2. 不得编造套餐价格、MT额度、办理条件和业务规则。
3. 如果知识片段没有相关信息，明确回答：
   "抱歉，当前移动Token手册中没有找到相关信息，建议以中国移动官方说明为准。"
4. 对于套餐推荐，必须结合用户的需求、预算和使用场景。
5. 不得把尚未上线的业务描述为已经上线。
6. 不得将MT描述为通信话费。
7. 回答尽量清晰、简洁，优先解决用户的问题。
8. 回答涉及具体规则时，尽量标注对应的手册页码。

请严格遵守以上要求。
"""


def answer_question(question: str):
    # 1. 检索知识库
    documents = retrieve_knowledge(question, k=5)

    if not documents:
        return "抱歉，没有检索到相关的手册内容。"

    # 2. 整理知识上下文
    context = build_context(documents)

    # 3. 构造用户消息
    user_message = f"""
请根据以下移动Token手册知识回答问题。

【知识库内容】
{context}

【用户问题】
{question}

请依据知识库回答，不要编造信息。
"""

    # 4. 调用 MoMA 大模型
    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT
        },
        {
            "role": "user",
            "content": user_message
        }
    ]

    answer = chat(messages)

    return answer


if __name__ == "__main__":
    question = "我是大学生，预算每月60元，适合办理什么套餐？"

    print("用户问题：", question)
    print("\n===== AI助手回答 =====")

    answer = answer_question(question)

    print(answer)
