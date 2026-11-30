from functools import lru_cache
from pathlib import Path

from langchain_chroma import Chroma

from app.rag.embeddings import LocalEmbeddings


# 获取项目根目录
BASE_DIR = Path(__file__).resolve().parents[2]

# 使用绝对路径，避免不同运行目录导致数据库不一致
CHROMA_DIR = BASE_DIR / "data" / "chroma"


@lru_cache(maxsize=1)
def get_vector_store():
    """
    获取已经持久化的Chroma向量数据库。

    向量库对象只初始化一次，后续问答直接复用；
    Embedding模型也由LocalEmbeddings内部的缓存复用。
    """
    embeddings = LocalEmbeddings()

    vector_store = Chroma(
        collection_name="mobile_token_manual",
        embedding_function=embeddings,
        persist_directory=str(CHROMA_DIR)
    )

    return vector_store


def retrieve_knowledge(question: str, k: int = 3):
    """
    根据用户问题检索相关知识片段。
    """
    vector_store = get_vector_store()

    results = vector_store.similarity_search(
        question,
        k=k
    )

    return results


def build_context(results):
    """
    将检索结果整理成大模型可以使用的上下文。
    """
    context = ""

    for i, doc in enumerate(results, start=1):
        context += (
            f"\\n知识片段{i}：\\n"
            f"来源：{doc.metadata.get('source')}\\n"
            f"页码：{doc.metadata.get('page')}\\n"
            f"内容：{doc.page_content}\\n"
        )

    return context


if __name__ == "__main__":
    print("========== 向量库诊断 ==========")
    print("项目根目录：", BASE_DIR)
    print("向量库绝对路径：", CHROMA_DIR)

    store = get_vector_store()

    print("Collection名称：", store._collection.name)
    print("Collection数据量：", store._collection.count())

    questions = [
        "MT月底会清零吗？",
        "当月发放的MT能不能结转到下个月？",
        "MT的有效期是多久？"
    ]

    for question in questions:
        print("\\n" + "=" * 60)
        print("测试问题：", question)

        docs = retrieve_knowledge(question, k=5)

        print("检索到的文档数量：", len(docs))

        for index, doc in enumerate(docs, start=1):
            print(f"\\n--- 文档{index} ---")
            print(doc.page_content[:500])

        print("\\n--- 最终上下文 ---")
        print(build_context(docs))

    print("\\n========== 诊断结束 ==========")
