
import os
import requests
from dotenv import load_dotenv

# 加载 .env
load_dotenv()

# 读取配置
api_key = os.getenv("MOMA_API_KEY")
url = os.getenv("MOMA_BASE_URL")
model = os.getenv("MOMA_MODEL")

if not api_key:
    raise ValueError("没有读取到 MOMA_API_KEY，请检查 .env")

headers = {
    "Authorization": f"Bearer {api_key}",
    "Content-Type": "application/json"
}

data = {
    "model": model,
    "messages": [
        {
            "role": "user",
            "content": "你是什么模型。"
        }
    ],
    "temperature": 0.7,
    "stream": False
}

try:
    response = requests.post(
        url,
        headers=headers,
        json=data,
        timeout=60
    )

    print("HTTP状态码：", response.status_code)

    if response.status_code == 200:
        result = response.json()

        print("MoMA API 调用成功！")
        print("模型回答：")
        print(result["choices"][0]["message"]["content"])

    else:
        print("请求失败：")
        print(response.content.decode("utf-8", errors="replace"))

except requests.exceptions.RequestException as e:
    print("请求异常：", e)

except (KeyError, ValueError) as e:
    print("响应解析异常：", e)
