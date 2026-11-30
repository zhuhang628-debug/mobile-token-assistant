
from app.rag.retriever import retrieve_knowledge, build_context
import sys
from pathlib import Path

# 将项目根目录加入模块搜索路径
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.rag.retriever import retrieve_knowledge, build_context
questions = [
    "MT月底会清零吗？",
    "当月发放的MT能不能结转到下个月？",
    "MT的有效期是多久？"
]

for question in questions:
    print("\n" + "=" * 60)
    print("测试问题：", question)

    docs = retrieve_knowledge(question, k=5)

    print("检索到的文档数量：", len(docs))

    for index, doc in enumerate(docs, start=1):
        print(f"\n--- 文档 {index} ---")
        print(doc.page_content[:500])

    print("\n--- 最终上下文 ---")
    print(build_context(docs))
