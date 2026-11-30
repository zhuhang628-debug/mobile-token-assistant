
import os
import requests
from dotenv import load_dotenv

# 加载 .env 配置
load_dotenv()

API_KEY = os.getenv("MOMA_API_KEY")
BASE_URL = os.getenv("MOMA_BASE_URL")
MODEL = os.getenv("MOMA_MODEL")


def chat(messages, temperature=0.2):
    """
    调用 MoMA 大模型，返回模型生成的文本。
    """

    if not API_KEY:
        raise ValueError("未配置 MOMA_API_KEY")

    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json"
    }

    data = {
        "model": MODEL,
        "messages": messages,
        "temperature": temperature,
        "stream": False
    }

    response = requests.post(
        BASE_URL,
        headers=headers,
        json=data,
        timeout=60
    )

    if response.status_code != 200:
        raise RuntimeError(
            f"MoMA API 调用失败：{response.status_code}，"
            f"{response.content.decode('utf-8', errors='replace')}"
        )

    result = response.json()

    choice = result["choices"][0]
    message = choice["message"]

    print("生成结束原因：", choice.get("finish_reason"))
    print("Token使用情况：", result.get("usage"))

    answer = message.get("content")

    if not answer:
        raise RuntimeError(
            "模型没有返回文本内容，请检查生成结束原因和模型响应。"
        )

    return answer


if __name__ == "__main__":
    messages = [
        {
            "role": "user",
            "content": "请用一句话介绍移动Token。"
        }
    ]

    answer = chat(messages)
    print("模型回答：", answer)
