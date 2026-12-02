# 移动 Token 智能导购助手

基于中国移动官方《1030移动Token手册》构建的 AI 智能导购问答系统。项目结合 **确定性业务规则、LLM 自然语言理解、RAG 知识检索和 LangGraph 工作流**，实现移动 Token 知识问答、套餐查询与推荐、MT 用量估算及多轮对话等功能。规则能够明确判断的问题优先使用确定性处理，其余问题再由模型和知识检索补充。

> **项目定位：** 竞赛演示与 AI Agent 应用开发技术验证项目，不等同于正式商用系统。套餐信息和业务规则以运营商最新官方说明为准。

## 1. 核心功能

- **知识问答**：手册中已覆盖的高频问题优先返回确定性答案；其余问题使用 BGE 和 Chroma 检索手册内容，再调用 MoMA 组织回答。
- **套餐查询与推荐**：基于结构化套餐数据，根据用户身份、预算、年龄和使用场景进行套餐筛选与推荐。
- **MT 用量估算**：依据手册中的模型参考示例估算 MT 消耗，结果仅供参考，不代表实际扣费。
- **业务规则处理**：对 MT 转赠、共享、结转、月底清零、会员兑换限制等明确规则进行确定性判断。
- **多轮对话**：通过 LangGraph 状态管理和 `thread_id` 维护会话上下文。
- **参数提取与路由**：先运行可确定的规则，再按需调用 MoMA；合并当前轮与历史画像，并由统一意图路由选择业务节点。
- **Guardrail 校验**：在相关业务节点中校验业务规则和生成结果，降低错误推荐及不合规回答风险。
- **Web 交互**：通过 FastAPI 提供后端接口，内置 HTML 页面实现聊天交互。

## 2. 技术栈

| 技术层 | 使用技术 | 主要用途 |
|---|---|---|
| Web 服务 | FastAPI、Uvicorn | HTTP 接口及网页服务 |
| Agent 工作流 | LangGraph | 意图路由、节点编排、会话状态管理 |
| 大模型调用 | MoMA API、Requests | 规则未覆盖时的参数理解、意图分类兜底及回答生成 |
| RAG | LangChain、BGE、Chroma | 文档切分、向量化及相似度检索 |
| Embedding | BAAI/bge-small-zh-v1.5 | 中文文本向量化 |
| 文档处理 | pypdf | PDF 文本提取 |
| 数据处理 | Python | 套餐数据及业务规则处理 |
| 配置管理 | python-dotenv | 从 `.env` 读取 API 配置 |
| 自动化测试 | pytest | 参数提取、会话状态、路由、业务规则及回答稳定性回归测试 |

## 3. 系统架构与处理流程

### 3.1 Agent 业务处理流程

```text
用户输入问题
     |
     v
FastAPI 接收请求并调用 LangGraph
     |
     v
memory_prepare：整理当前会话历史与上下文
     |
      v
parameter_extract：参数提取与状态合并
     |
      +-- conversation_state.py：合并本轮参数与历史画像
      +-- intent_router.py：确定性规则优先，LLM 意图作为兜底
     |
      v
按路由进入一个业务节点
  package_query / clarify / rule
  recommend / estimate / rag
     |
 相关节点内部执行 Guardrail 校验
      |
      v
memory_save：保存本轮对话
      |
      v
返回回答及 thread_id
```

`conversation_state.py` 负责画像字段的更新、继承和显式清除；`intent_router.py` 负责确定性优先的意图判断及部分高频知识答案。`workflow.py` 仍负责 LangGraph 编排、历史追问关联和路由到具体节点。Guardrail 是相关节点中的处理逻辑，不是独立的 LangGraph 节点。

### 3.2 RAG 知识库处理流程

RAG 分为知识库构建和在线检索两个阶段。

**知识库构建阶段：**

```text
官方 PDF 手册
      |
      v
PDF 文本解析
      |
      v
文本切分（Chunk）
      |
      v
BGE Embedding 向量化
      |
      v
写入 Chroma 向量数据库
```

**在线问答阶段：**

```text
用户问题
    |
    v
检查确定性高频知识答案
    | 命中                         | 未命中
    v                              v
直接形成答案                 BGE 向量化并检索 Chroma
    |                              |
    |                              v
    |                         结合检索内容调用 MoMA
    |                              |
    +--------------+---------------+
                   v
          执行节点内的安全校验
```

项目中包含已经构建好的 `data/chroma/` 持久化向量数据库。正常聊天时直接复用已有向量库，不会每次重新解析整本 PDF、切分和向量化全部文档。用户问题仍需要实时向量化，以执行相似度检索。

## 4. 项目目录

```text
mobile-token-assistant/
├── app/
│   ├── agents/
│   │   ├── guardrail.py
│   │   ├── conversation_state.py
│   │   ├── intent_router.py
│   │   ├── mt_estimator.py
│   │   ├── parameter_extractor.py
│   │   ├── recommend_agent.py
│   │   └── workflow.py
│   ├── api/
│   │   ├── main.py
│   │   └── static/
│   │       └── index.html
│   ├── core/
│   │   └── moma_client.py
│   ├── knowledge/
│   │   ├── package_rules.py
│   │   └── pdf_loader.py
│   └── rag/
│       ├── embeddings.py
│       ├── qa_chain.py
│       ├── retriever.py
│       ├── splitter.py
│       └── vector_store.py
├── data/
│   ├── chroma/
│   ├── processed/
│   │   ├── mobile_token_manual.json
│   │   └── mobile_token_manual.md
│   └── raw/
│       └── 1030移动Token手册.pdf
├── scripts/
│   └── test_moma.py
├── tests/
│   ├── test_conversation_regressions.py
│   ├── test_extended_regression_rules.py
│   ├── test_failed_three_questions.py
│   ├── test_parameter_extractor.py
│   ├── test_qa_stability.py
│   ├── test_question_regressions.py
│   ├── test_recommendation_fallback.py
│   ├── test_redesigned_architecture.py
│   ├── test_retrieval.py
│   └── evaluation/
│       ├── evaluation_dataset.json
│       ├── evaluation_dataset_extended.json
│       ├── evaluation_report.json
│       ├── evaluation_report_22.json
│       ├── evaluation_report_extended.json
│       ├── run_evaluation.py
│       └── run_extended_evaluation.py
├── .env.example
├── .gitignore
├── PERFORMANCE_OPTIMIZATION.md
├── README.md
├── requirements.txt
└── requirements-lock.txt
```

## 5. 环境要求

- 操作系统：Windows 10/11
- Python：3.10.x
- 网络：能够访问 MoMA 赛事平台 API
- 本地模型：`BAAI/bge-small-zh-v1.5`
- 向量数据库：项目提供的 Chroma 持久化数据

### BGE 模型说明

项目当前使用：

```python
SentenceTransformer(
    "BAAI/bge-small-zh-v1.5",
    local_files_only=True
)
```

`local_files_only=True` 表示模型加载时只使用本地缓存，不会自动从 Hugging Face 下载模型。

首次运行前，需要在本机准备完整的 BGE 模型缓存。如果更换电脑，需要提前下载或迁移模型，并确保 SentenceTransformer 能够通过模型名称找到对应缓存。

仅复制 Chroma 数据库文件不能替代 Embedding 模型本身。

## 6. 安装与配置

### 6.1 创建 Python 虚拟环境

在项目根目录打开 PowerShell：

```powershell
python -m venv .venv

.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
```

### 6.2 安装项目依赖

```powershell
pip install -r requirements.txt
```

项目同时提供 `requirements-lock.txt`，记录开发环境的完整依赖版本。

如果需要尽量复现原开发环境，可以在兼容的 Python 3.10 环境中执行：

```powershell
pip install -r requirements-lock.txt
```

说明：

- `requirements.txt`：项目直接依赖及对应版本。
- `requirements-lock.txt`：完整环境依赖锁定记录。
- 完整锁定文件包含较多间接依赖，安装时间及平台兼容性可能因操作系统、Python 版本和硬件环境而异。

### 6.3 配置 MoMA API

复制环境变量模板：

```powershell
Copy-Item .env.example .env
```

在项目根目录编辑 `.env`，填写赛事平台提供的配置：

```dotenv
MOMA_API_KEY=你的MoMA_API_Key
MOMA_BASE_URL=https://moma.cmecloud.cn/cmt/v1/chat/completions
MOMA_MODEL=DeepSeek-V4.1-Flash
```

**安全要求：**

`.env` 只保存在本机，不要上传到 Git 仓库、竞赛提交包或公开聊天窗口。分享项目时只提供 `.env.example`，不要暴露真实 API Key。

## 7. 启动项目

确认已经激活虚拟环境，并完成 BGE 模型缓存及 `.env` 配置。

在项目根目录执行：

```powershell
python -m uvicorn app.api.main:app --host 127.0.0.1 --port 8000
```

启动成功后，可以访问：

| 功能 | 地址 |
|---|---|
| 聊天页面 | http://127.0.0.1:8000/ |
| FastAPI 接口文档 | http://127.0.0.1:8000/docs |
| 健康检查 | http://127.0.0.1:8000/health |

### 聊天接口

接口地址：

```text
POST /api/chat
```

请求体示例：

```json
{
  "question": "我是大学生，预算每月60元，适合办理什么套餐？",
  "thread_id": "demo-session-001"
}
```

字段说明：

- `question`：用户提出的问题。
- `thread_id`：会话编号，用于维护多轮对话上下文。

同一个 `thread_id` 用于延续同一会话；不同 `thread_id` 对应不同会话。

## 8. 测试与评测

### 8.1 自动化回归测试

项目使用 pytest 进行自动化测试。

如果环境尚未安装 pytest：

```powershell
pip install pytest
```

运行全部自动化测试：

```powershell
python -m pytest tests -v
```

当前自动化回归测试主要覆盖：

- 参数识别、预算与年龄边界以及画像继承和清除。
- 意图路由、高频知识问答和原失败问题回归。
- 套餐推荐兜底、业务规则边界及问答稳定性。

### 8.2 单项测试

```powershell
python -m pytest tests/test_parameter_extractor.py -v -k "not single_questions and not multi_turn"

python -m pytest tests/test_conversation_regressions.py tests/test_question_regressions.py -v

python .\app\knowledge\package_rules.py
```

`tests/test_retrieval.py` 是手动检索诊断脚本，不是 pytest 用例；运行它需要本地 BGE 模型和 Chroma 数据库。

### 8.3 官方评测集

先启动 FastAPI 服务，再打开另一个 PowerShell 窗口，在项目根目录执行：

```powershell
python .\tests\evaluation\run_evaluation.py
```

评测脚本通过本地：

```text
http://127.0.0.1:8000/api/chat
```

调用项目接口，并将结果写入：

```text
tests/evaluation/evaluation_report.json
```

评测会实际调用模型，可能消耗 MoMA API 额度。

如需把本次完整 22 题结果单独保存到 `evaluation_report_22.json`，执行：

```powershell
python .\tests\evaluation\run_evaluation.py --limit 22
```

不带 `--limit` 时会写入 `evaluation_report.json`；带 `--limit 22` 时会写入 `evaluation_report_22.json`。

## 9. 项目测试与验收记录

### 9.1 当前自动化回归测试

最近一次记录（2026-12-02）：`58 passed in 33.38s`。测试覆盖参数与会话状态、路由、规则边界、推荐兜底和问答稳定性。

### 9.2 官方 22 题评测

当前工作区中的官方 22 题评测报告记录为全部通过：

| 评测类别 | 通过数量 |
|---|---:|
| 事实问答 | 12/12 |
| 场景导购 | 5/5 |
| 多轮对话 | 2/2 |
| 边界与红线 | 3/3 |
| **总计** | **22/22** |

评测结果：

- 通过数量：22
- 失败数量：0
- API 失败数量：0
- 样例通过率：100%

结果文件：`tests/evaluation/evaluation_report_22.json`。该成绩只代表这份评测集及该次运行环境下的表现；重新运行后以新报告为准。

### 9.3 历史新环境验收记录（2026-11-30）

在新建的 Python 3.10.11 虚拟环境中，完成以下验证：

| 验收项目 | 实际结果 |
|---|---|
| Python 环境及依赖安装 | 成功 |
| BGE 本地模型加载 | 成功 |
| BGE 向量维度 | 512 |
| Chroma 数据库连接 | 成功 |
| Chroma 数据量 | 16 条 |
| FastAPI 服务启动 | 成功 |
| 首页、健康检查、API 文档 | 正常 |
| MoMA API 调用 | 成功 |
| 中文请求与响应 | 正常 |
| Agent 参数提取及意图路由 | 正常 |
| Guardrail 校验 | 通过 |
| 网页端完整聊天交互 | 正常 |
| pytest 自动化测试 | 4 passed，0 failed |

当时自动化测试结果为 `4 passed in 33.27s`。这是历史环境验收记录，不代表后续版本仍自动保持相同表现；请以本节当前测试记录和重新运行结果为准。

## 10. 关键业务规则

以下规则来自项目使用的官方手册及结构化业务规则数据。实际办理前应以运营商最新公告为准。

- 1 元对应 100 万 MT。
- MobileAI 学霸计划包含 59、79、99 元档，分别对应 3000 万、6000 万、1 亿 MT。
- 学霸计划手册所述年龄条件为 30 岁以内。
- 达人计划在手册中标注为“即将上线”，不能表述为已开放办理。
- MT 不可转赠、不可共享、不可结转，月底自动清零。
- 每人每月最多兑换 3 款 AI 应用会员。
- 加油包不能兑换 AI 应用会员，仅供直接消耗。
- 手册中加油包次包的计费单位存在待核验信息，项目不自行推断。
- MT 是 AI 服务使用的计量及扣费单位，不等同于通信话费。
- MT 用量估算依据手册中的参考示例，不是实际账单或官方固定扣费承诺。

## 11. 已知限制

- **会话持久化**：LangGraph 当前使用 `InMemorySaver` 保存会话状态，服务进程重启后，内存中的会话历史会清空。
- **知识库更新**：当前 RAG 知识库基于提供的官方手册构建。手册更新后，需要重新解析、切分并构建向量数据库。
- **MT 估算精度**：估算依据有限的手册示例，不应当作为所有模型、所有请求的精确计费公式。
- **规则覆盖范围**：关键词路由和评测集覆盖范围有限，遇到手册没有明确说明的问题，应提示用户核实官方信息。
- **生产环境能力**：当前项目以竞赛演示和功能验证为目标，尚未实现生产环境所需的完整鉴权、持久化会话、并发治理及监控体系。

## 12. 安全与提交说明

提交或分享项目前，请检查：

- 不包含 `.env`、真实 API Key、个人凭证。
- 不包含 `.venv`、`.mineru-venv` 等虚拟环境目录。
- 不包含 `__pycache__`、`.pyc`、`.pytest_cache` 等缓存文件。
- 保留 `data/chroma/` 完整目录及其持久化文件。
- 保留 `data/raw/` 官方 PDF 手册。
- 保留 `data/processed/` 知识处理文件。
- 保留 `tests/` 自动化测试及官方评测数据。
- 保留 `.env.example`、`requirements.txt` 和 `requirements-lock.txt`。

**特别注意：** 不要随意删除或重建 `data/chroma/`。只有在官方手册更新或向量数据库损坏时，才需要重新构建知识库。

修改核心工作流、参数提取或业务规则后，应重新运行自动化测试和官方评测，确认没有引入回归问题。

---

**项目名称：** 移动 Token 智能导购助手  
**项目类型：** AI Agent 应用开发 / RAG 知识问答 / 智能导购  
**核心技术：** Python、FastAPI、LangGraph、LangChain、RAG、Chroma、BGE、MoMA API
