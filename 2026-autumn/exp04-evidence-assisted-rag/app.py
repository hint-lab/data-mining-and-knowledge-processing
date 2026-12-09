"""Streamlit front end for the controlled dual-track comparison."""
from __future__ import annotations

import argparse
import hashlib
import json

import streamlit as st

from run_lab import add_retrieval_arguments, compare_question, prepare_engine, prepare_prompt


LABELS = {"baseline": "A 普通 RAG", "enhanced": "B 知识辅助 RAG"}


def anchor_for(track: str, citation: str) -> str:
    key = hashlib.sha256(citation.encode("utf-8")).hexdigest()[:20]
    return "source-" + track + "-" + key


def evidence_table(rows: list[dict]) -> list[dict]:
    return [
        {
            "排名": item["rank"],
            "原向量排名": item["baseline_rank"],
            "段落": item["citation"],
            "向量相似度": round(item["similarity"], 4),
            "当前综合分": round(item["score"], 4),
            "核验三元组命中数": len(item["hits"]),
        }
        for item in rows
    ]


def show_track(track: str, result: dict) -> None:
    st.subheader(LABELS[track])
    st.dataframe(evidence_table(result["evidence"]), hide_index=True)

    st.markdown("**回答与引用**")
    status = result["answer_status"]
    if status == "evidence-only":
        st.info("本次只运行证据检索，未生成模型回答。")
    elif status == "error":
        st.error("模型请求未完成")
        st.text(result["error"])
    else:
        # Render model output as plain text. Only the app creates navigation links.
        st.text(result["answer"])
        if result["citations"]:
            for citation in result["citations"]:
                st.markdown(f"[查看引用段落 {citation}](#{anchor_for(track, citation)})")
        elif not result["explicit_refusal"]:
            st.warning("回答未包含可在本链路原文中追溯的段落引用。")
        if result["invalid_citations"]:
            st.warning("以下引用不在本链路的三个证据段中。")
            st.text(", ".join(result["invalid_citations"]))

    st.markdown("**送入模型的原文段落**" if status == "generated" else "**本链路的证据段落**")
    for item in result["evidence"]:
        anchor = anchor_for(track, item["citation"])
        st.markdown(f'<span id="{anchor}"></span>', unsafe_allow_html=True)
        with st.expander(f'{item["rank"]}. {item["citation"]}', expanded=False):
            st.text(item["title"])
            st.text(item["text"])
            if item["source_url"]:
                st.link_button("打开文献来源", item["source_url"])
            for triple in item["hits"]:
                st.text(f'{triple["head"]} → {triple["relation"]} → {triple["tail"]}')
                st.text(triple["evidence"])


def main() -> None:
    st.set_page_config(page_title="抽取结果辅助的文档问答", layout="wide")
    parser = argparse.ArgumentParser(description=__doc__)
    add_retrieval_arguments(parser)
    args = parser.parse_args()

    st.title("抽取结果辅助的文档问答")
    st.caption("共享 10 个候选段落。两条链路各取前 3 个段落，使用同一个回答模型和 Prompt。")
    with st.form("question"):
        question = st.text_area("问题")
        submitted = st.form_submit_button("双轨比较", type="primary")

    if submitted:
        st.session_state.pop("comparison", None)
        if not question.strip():
            st.error("请输入一个问题。")
        else:
            with st.spinner("检索共享候选并比较两种排序…"):
                try:
                    prompt = prepare_prompt(args.prompt)
                    engine, catalog = prepare_engine(args)
                    try:
                        row = {"id": "interactive", "kind": "unlabelled", "question": question.strip(), "relevant": []}
                        record = compare_question(engine, row, catalog, prompt, args.model)
                        st.session_state["comparison"] = record
                    finally:
                        engine.close()
                except (ValueError, RuntimeError, OSError) as exc:
                    st.error(str(exc))
    record = st.session_state.get("comparison")
    if not record:
        return

    st.caption(f'向量后端 {record["config"]["backend"]}，回答模型 {record["config"]["answer_model"] or "未设置"}。')
    if record["fallback"]:
        st.caption("共享候选中没有获得知识加分的段落，B 回退到 A 的排序。")
    if record["matched_entities"]:
        st.text("问题命中实体：" + "、".join(record["matched_entities"]))
    with st.expander("查看共享的 10 个候选段落"):
        st.dataframe(evidence_table(record["candidates"]), hide_index=True)

    for column, track in zip(st.columns(2), LABELS, strict=True):
        with column:
            show_track(track, record["tracks"][track])

    st.download_button(
        "下载本题 JSON 日志",
        data=json.dumps(record, ensure_ascii=False, indent=2),
        file_name="rag-question.json",
        mime="application/json",
    )


if __name__ == "__main__":
    main()
