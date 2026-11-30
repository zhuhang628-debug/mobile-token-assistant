
from langchain_text_splitters import RecursiveCharacterTextSplitter
from app.knowledge.pdf_loader import load_pdf

def split_documents(documents):
    """
    将PDF提取的文本切分成多个Chunk。
    保留每个Chunk对应的来源和页码。
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=600,
        chunk_overlap=100,
        separators=["\n\n", "\n", "。", "！", "？", "；", " ", ""]
    )
    texts=[doc["content"] for doc in documents]
    metadatas=[doc["metadata"] for doc in documents]
    chunks=splitter.create_documents(
        texts=texts,
        metadatas=metadatas,
    )
    return chunks
if __name__=="__main__":
    documents=load_pdf(
        "../../data/raw/1030移动Token手册.pdf"
    )
    chunks=split_documents(documents)
    print("原始页面数：",len(documents))
    print("切分后Chunk数量：",len(chunks))
    for i,chunk in enumerate(chunks[:5]):
        print(f"\nChunk{i+1}")
        print("来源：",chunk.metadata)
        print("内容：",chunk.page_content)