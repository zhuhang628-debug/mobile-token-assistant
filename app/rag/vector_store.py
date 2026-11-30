from pathlib import Path

from langchain_chroma import Chroma

from app.knowledge.pdf_loader import load_pdf, PDF_PATH
from app.rag.splitter import split_documents
from app.rag.embeddings import LocalEmbeddings


# 项目根目录：mobile-token-assistant
BASE_DIR = Path(__file__).resolve().parents[2]
CHROMA_DIR = BASE_DIR / "data" / "chroma"


def create_vector_store():
    """
    重新构建移动Token手册向量库。

    注意：该函数会清理当前 collection 的旧记录并重新写入。
    日常聊天不需要执行此函数，只有手册内容更新或向量库损坏时才运行。
    """
    if not PDF_PATH.exists():
        raise FileNotFoundError(f"官方手册PDF不存在：{PDF_PATH}")

    CHROMA_DIR.mkdir(parents=True, exist_ok=True)

    # 1. 加载PDF
    documents = load_pdf(str(PDF_PATH))

    # 2. 切分文本
    chunks = split_documents(documents)

    # 3. 加载缓存的Embedding模型
    embeddings = LocalEmbeddings()

    # 4. 创建或连接Chroma向量数据库
    vector_store = Chroma(
        collection_name="mobile_token_manual",
        embedding_function=embeddings,
        persist_directory=str(CHROMA_DIR)
    )

    # 5. 清理当前collection旧数据，避免重复写入
    existing_data = vector_store.get()

    if existing_data["ids"]:
        vector_store.delete(ids=existing_data["ids"])

    # 6. 写入新的Chunk及其向量
    vector_store.add_documents(chunks)

    print("向量数据库创建完成！")
    print("PDF路径：", PDF_PATH)
    print("Chroma路径：", CHROMA_DIR)
    print("写入Chunk数量：", len(chunks))
    print("数据库实际数据量：", vector_store._collection.count())

    return vector_store


if __name__ == "__main__":
    vector_store = create_vector_store()

    # 7. 测试语义检索
    query = "移动Token月底没有用完会怎么样？"
    results = vector_store.similarity_search(query, k=3)

    print("\\n===== 检索结果 =====")

    for i, doc in enumerate(results, start=1):
        print(f"\\n第{i}条结果")
        print("来源：", doc.metadata)
        print("内容：", doc.page_content)
