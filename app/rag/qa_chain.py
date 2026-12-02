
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

NO_EVIDENCE_ANSWER = (
    "抱歉，当前移动Token手册中没有找到相关信息，建议以中国移动官方说明为准。"
)


def answer_question(question: str):
    """基于手册检索回答；检索或生成暂不可用时给出一致的安全答复。"""
    try:
        documents = retrieve_knowledge(question, k=5)
    except Exception as exc:
        print(f"[qa_chain] 知识检索失败：{type(exc).__name__}: {exc}")
        return NO_EVIDENCE_ANSWER

    if not documents:
        return NO_EVIDENCE_ANSWER

    try:
        context = build_context(documents)
        if not context or not context.strip():
            return NO_EVIDENCE_ANSWER

        user_message = f"""
请根据以下移动Token手册知识回答问题。

【知识库内容】
{context}

【用户问题】
{question}

请依据知识库回答，不要编造信息。
"""

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ]
        answer = chat(messages)
        if not isinstance(answer, str) or not answer.strip():
            return NO_EVIDENCE_ANSWER
        return answer.strip()
    except Exception as exc:
        print(f"[qa_chain] 回答生成失败：{type(exc).__name__}: {exc}")
        return NO_EVIDENCE_ANSWER


if __name__ == "__main__":
    question = "我是大学生，预算每月60元，适合办理什么套餐？"

    print("用户问题：", question)
    print("\n===== AI助手回答 =====")

    answer = answer_question(question)

    print(answer)
