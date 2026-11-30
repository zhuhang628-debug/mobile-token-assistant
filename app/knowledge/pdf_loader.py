
import json
import re
from pathlib import Path

from pypdf import PdfReader


# 项目根目录：mobile-token-assistant
BASE_DIR = Path(__file__).resolve().parents[2]

# 原始PDF目录
RAW_DIR = BASE_DIR / "data" / "raw"

# 解析结果保存目录
PROCESSED_DIR = BASE_DIR / "data" / "processed"

# 当前需要解析的PDF
PDF_PATH = RAW_DIR / "1030移动Token手册.pdf"


def clean_text(text: str) -> str:
    """
    对PDF提取的文本进行基础清理。
    不主动删除业务内容，避免误删价格、数字和规则。
    """
    if not text:
        return ""

    # 统一换行符
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # 清除每行首尾多余空格
    lines = [line.strip() for line in text.split("\n")]

    # 连续空行最多保留一行
    cleaned_lines = []
    previous_blank = False

    for line in lines:
        if not line:
            if not previous_blank:
                cleaned_lines.append("")
            previous_blank = True
        else:
            cleaned_lines.append(line)
            previous_blank = False

    return "\n".join(cleaned_lines).strip()


def load_pdf(file_path: str):
    """
    读取PDF，提取每一页文本。
    保留来源文件名和页码。
    """

    pdf_path = Path(file_path)

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF不存在：{pdf_path}")

    reader = PdfReader(str(pdf_path))

    documents = []

    for page_number, page in enumerate(reader.pages, start=1):

        # 提取当前页文本
        raw_text = page.extract_text() or ""

        # 基础清理
        cleaned_text = clean_text(raw_text)

        # 保留空白页，方便检查解析完整性
        documents.append({
            "content": cleaned_text,
            "metadata": {
                "source": pdf_path.name,
                "page": page_number
            },
            "is_empty": not bool(cleaned_text)
        })

    return documents


def save_documents(documents, source_name: str):
    """
    将解析结果保存为JSON和Markdown。
    """

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    # 输出文件路径
    json_path = PROCESSED_DIR / "mobile_token_manual.json"
    md_path = PROCESSED_DIR / "mobile_token_manual.md"

    # 统计信息
    total_pages = len(documents)
    empty_pages = sum(1 for doc in documents if doc["is_empty"])

    # 1. 保存JSON
    json_data = {
        "source": source_name,
        "total_pages": total_pages,
        "empty_pages": empty_pages,
        "pages": documents
    }

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            json_data,
            f,
            ensure_ascii=False,
            indent=2
        )

    # 2. 保存Markdown
    md_content = [
        f"# {source_name}",
        "",
        f"- PDF总页数：{total_pages}",
        f"- 空白或未提取到文本的页面：{empty_pages}",
        ""
    ]

    for doc in documents:
        page_number = doc["metadata"]["page"]

        md_content.append(f"## 第{page_number}页")
        md_content.append("")

        if doc["is_empty"]:
            md_content.append("> 本页未提取到文本，请检查是否为扫描图片或空白页。")
        else:
            md_content.append(doc["content"])

        md_content.append("")

    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_content))

    return json_path, md_path


if __name__ == "__main__":

    print("开始解析移动Token手册...")

    # 使用绝对路径，不受PyCharm工作目录影响
    docs = load_pdf(PDF_PATH)

    # 保存解析结果
    json_path, md_path = save_documents(
        docs,
        PDF_PATH.name
    )

    # 输出解析统计
    total_pages = len(docs)
    empty_pages = sum(1 for doc in docs if doc["is_empty"])

    print("\n========== PDF解析完成 ==========")
    print(f"PDF总页数：{total_pages}")
    print(f"成功提取文本页数：{total_pages - empty_pages}")
    print(f"未提取到文本页数：{empty_pages}")

    print(f"\nJSON文件：{json_path}")
    print(f"Markdown文件：{md_path}")

    print("\n========== 页面预览 ==========")

    for doc in docs:
        page = doc["metadata"]["page"]

        print(f"\n第{page}页")

        if doc["is_empty"]:
            print("未提取到文本")
        else:
            print(doc["content"][:300])
