from functools import lru_cache

from sentence_transformers import SentenceTransformer
from langchain_core.embeddings import Embeddings


class LocalEmbeddings(Embeddings):
    """
    本地 BGE Embedding 封装。

    通过 get_embedding_model() 缓存底层 SentenceTransformer 实例，
    避免每次执行向量检索时重复加载模型。
    """

    def __init__(self):
        self.model = get_embedding_model()

    def embed_documents(self, texts):
        vectors = self.model.encode(
            texts,
            normalize_embeddings=True
        )
        return vectors.tolist()

    def embed_query(self, text):
        query = "为这个句子生成表示以用于检索相关文章：" + text
        vector = self.model.encode(
            query,
            normalize_embeddings=True
        )
        return vector.tolist()


@lru_cache(maxsize=1)
def get_embedding_model():
    """
    获取全局共享的Embedding模型实例。

    lru_cache(maxsize=1)表示只缓存一个模型实例；
    后续调用直接复用，不再重复初始化SentenceTransformer。
    """
    return SentenceTransformer(
        "BAAI/bge-small-zh-v1.5",
        local_files_only=True
    )


if __name__ == "__main__":
    embeddings = LocalEmbeddings()

    test_texts = [
        "移动Token是什么？",
        "移动Token月底会清零吗？"
    ]

    vectors = embeddings.embed_documents(test_texts)

    print("向量数量：", len(vectors))
    print("单个向量维度：", len(vectors[0]))

    query_vector = embeddings.embed_query("MT月底会不会清零？")

    print("问题向量维度：", len(query_vector))
