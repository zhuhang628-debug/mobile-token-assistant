from types import SimpleNamespace

import pytest

import app.rag.qa_chain as qa_chain


def test_qa_without_retrieved_evidence_uses_canonical_reply(monkeypatch):
    monkeypatch.setattr(qa_chain, "retrieve_knowledge", lambda *args, **kwargs: [])

    answer = qa_chain.answer_question("移动Token如何办理？")

    assert "当前移动Token手册中没有找到相关信息" in answer
    assert "官方说明" in answer


def test_qa_model_failure_returns_canonical_reply(monkeypatch):
    documents = [SimpleNamespace(page_content="测试知识", metadata={"page": 1})]
    monkeypatch.setattr(qa_chain, "retrieve_knowledge", lambda *args, **kwargs: documents)
    monkeypatch.setattr(qa_chain, "build_context", lambda docs: "测试知识")

    def fail_chat(*args, **kwargs):
        raise TimeoutError("simulated model timeout")

    monkeypatch.setattr(qa_chain, "chat", fail_chat)

    answer = qa_chain.answer_question("测试问题")

    assert "当前移动Token手册中没有找到相关信息" in answer
    assert "官方说明" in answer


@pytest.mark.parametrize("bad_answer", [None, "", "   ", {"answer": "看似正确"}])
def test_qa_empty_or_invalid_model_answer_returns_canonical_reply(monkeypatch, bad_answer):
    documents = [SimpleNamespace(page_content="测试知识", metadata={"page": 1})]
    monkeypatch.setattr(qa_chain, "retrieve_knowledge", lambda *args, **kwargs: documents)
    monkeypatch.setattr(qa_chain, "build_context", lambda docs: "测试知识")
    monkeypatch.setattr(qa_chain, "chat", lambda *args, **kwargs: bad_answer)

    answer = qa_chain.answer_question("测试问题")

    assert "当前移动Token手册中没有找到相关信息" in answer


def test_qa_preserves_nonempty_model_answer(monkeypatch):
    documents = [SimpleNamespace(page_content="手册答案", metadata={"page": 2})]
    monkeypatch.setattr(qa_chain, "retrieve_knowledge", lambda *args, **kwargs: documents)
    monkeypatch.setattr(qa_chain, "build_context", lambda docs: "手册答案")
    monkeypatch.setattr(qa_chain, "chat", lambda *args, **kwargs: "根据手册，答案是X。")

    assert qa_chain.answer_question("测试问题") == "根据手册，答案是X。"
