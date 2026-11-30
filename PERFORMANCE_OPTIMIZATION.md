# 本次性能优化记录

## 已完成
- `app/rag/embeddings.py`：通过 `lru_cache(maxsize=1)` 缓存 `SentenceTransformer` 实例，避免每次检索重复加载BGE模型。
- `app/rag/retriever.py`：缓存Chroma向量库实例，避免每次问答重复创建向量库客户端。
- `app/rag/vector_store.py`：统一使用基于项目文件位置计算的绝对路径，避免从不同工作目录执行时找不到PDF或Chroma目录。

## 未做的改动
- 未修改 `workflow.py`、`parameter_extractor.py`、`guardrail.py` 等已通过官方22题评测的核心业务逻辑。
- 尚未接入流式输出；下一阶段将单独改造MoMA流式客户端、LangGraph最终回答节点、FastAPI StreamingResponse和前端Fetch读取逻辑。

## 更新后验证
在项目根目录、激活虚拟环境后，先运行：
```powershell
python -m compileall -q app
python .\tests\test_retrieval.py
```
然后启动服务，再运行官方评测：
```powershell
uvicorn app.api.main:app --reload
```
另开一个PowerShell窗口：
```powershell
python .\tests\evaluation\run_evaluation.py
```

注意：不要执行 `python app/rag/vector_store.py` 作为日常启动步骤。该脚本会重建并覆盖当前collection中的向量数据。
