
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.agents.workflow import run_workflow


# ==============================
# 一、项目路径
# ==============================

BASE_DIR = Path(__file__).resolve().parent
INDEX_FILE = BASE_DIR / "static" / "index.html"


# ==============================
# 二、创建 FastAPI 应用
# ==============================

app = FastAPI(
    title="移动 Token 智能导购助手",
    description="基于 LangGraph 和 RAG 的智能导购问答系统",
    version="1.0.0"
)


# ==============================
# 三、请求和响应数据模型
# ==============================

class ChatRequest(BaseModel):
    question: str = Field(
        min_length=1,
        max_length=2000,
        description="用户提出的问题"
    )

    thread_id: str | None = Field(
        default=None,
        max_length=100,
        description="多轮对话会话编号"
    )


class ChatResponse(BaseModel):
    answer: str
    thread_id: str
    recommendations: list[dict] = Field(default_factory=list)


# ==============================
# 四、首页接口
# ==============================

@app.get("/")
def index():

    if not INDEX_FILE.exists():
        raise HTTPException(
            status_code=404,
            detail="聊天页面不存在，请检查 static/index.html"
        )

    return FileResponse(INDEX_FILE)


# ==============================
# 五、健康检查接口
# ==============================

@app.get("/health")
def health_check():

    return {
        "status": "ok",
        "message": "移动 Token 智能导购助手运行正常"
    }


# ==============================
# 六、聊天接口
# ==============================

@app.post("/api/chat", response_model=ChatResponse)
def chat(request: ChatRequest):

    question = request.question.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="问题不能为空"
        )

    thread_id = (
        request.thread_id.strip()
        if request.thread_id and request.thread_id.strip()
        else ""
    )

    if not thread_id:
        thread_id = str(uuid4())

    try:

        result = run_workflow(
            question=question,
            thread_id=thread_id
        )

        return ChatResponse(
            answer=result["answer"],
            thread_id=thread_id,
            recommendations=result.get("recommendations", [])
        )

    except Exception as e:

        print("Agent执行异常：", repr(e))

        raise HTTPException(
            status_code=500,
            detail="助手暂时无法回答，请稍后重试。"
        )
