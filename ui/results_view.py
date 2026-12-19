"""Views for Interface 1 (Individual Answer + Insights) and Interface 2 (All-Methods Timing & Accuracy Comparison)."""
from __future__ import annotations

import html

import pandas as pd
import streamlit as st

from backend.app.registry import ARCHITECTURES
from ui import theme
from ui.method_catalog import METHOD_INSIGHTS


def _acc_kind(pct: int | float | None) -> str:
    if pct is None:
        return "na"
    return "good" if pct >= 80 else "mid" if pct >= 50 else "low"


def _acc_bar_color(pct: int | float | None) -> str:
    if pct is None:
        return "#94A3B8"
    return "#10B981" if pct >= 80 else "#F59E0B" if pct >= 50 else "#EF4444"


def acc_chip(ev: dict | None) -> str:
    ev = ev or {}
    pct = ev.get("accuracy_pct")
    if pct is None:
        return theme.chip("Accuracy n/a", "na", "Accuracy could not be measured for this run")
    return theme.chip(f"Accuracy {pct}%", _acc_kind(pct), ev.get("ai_judge_reason", ""))


def _fmt_retrieval_time(ms: float) -> str:
    if ms < 1000:
        return f"{ms:.0f} ms"
    return f"{ms / 1000:.2f}s"


def render_method_insights_panel(arch_key: str, result: dict | None = None) -> None:
    cls = ARCHITECTURES.get(arch_key)
    meta = METHOD_INSIGHTS.get(arch_key, {})
    name = cls.name if cls else arch_key
    desc = cls.description if cls else ""
    badge = meta.get("badge", "RAG")

    with st.container(border=True):
        st.markdown(
            f'<div class="sec-head">'
            f'<div><div class="insight-kicker">Method Insights</div>'
            f'<div class="section-title">{html.escape(name)}</div></div>'
            f'<span class="chip active-pill">{html.escape(badge)}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )

        st.markdown(
            f'<div class="insight-card">'
            f'<div class="insight-kicker">Description</div>'
            f'<div style="font-size:0.88rem;color:#1E293B;line-height:1.5;font-weight:500;">'
            f'{html.escape(desc)}</div>'
            f'<div style="font-size:0.81rem;color:#64748B;line-height:1.45;margin-top:0.35rem;">'
            f'{html.escape(meta.get("summary", ""))}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        steps = meta.get("steps", [])
        if steps:
            steps_html = "".join(
                f'<div class="insight-step"><span class="insight-num">{i}</span><span>{html.escape(step)}</span></div>'
                for i, step in enumerate(steps, start=1)
            )
            st.markdown(
                f'<div class="insight-card">'
                f'<div class="insight-kicker">Pipeline Architecture</div>'
                f'{steps_html}'
                f'</div>',
                unsafe_allow_html=True,
            )

        best_for = meta.get("best_for", "")
        tradeoff = meta.get("tradeoff", "")
        if best_for or tradeoff:
            st.markdown(
                f'<div class="insight-card">'
                f'<div class="insight-kicker">Strengths & Trade-offs</div>'
                f'<div style="font-size:0.82rem;color:#334155;line-height:1.45;margin-bottom:0.28rem;">'
                f'<b>Best for:</b> {html.escape(best_for)}</div>'
                f'<div style="font-size:0.82rem;color:#475569;line-height:1.45;">'
                f'<b>Trade-off:</b> {html.escape(tradeoff)}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

        if result:
            m = result.get("metrics") or {}
            decisions = result.get("decisions") or []
            if decisions:
                st.markdown('<div class="insight-kicker">Decision Trace</div>', unsafe_allow_html=True)
                for d in decisions:
                    st.markdown(f"- {d}")
            st.caption(
                f"Retrieving {_fmt_retrieval_time(m.get('retrieval_time_ms', 0.0))} · "
                f"Generation {m.get('generation_time_ms', 0.0) / 1000:.2f}s · "
                f"{m.get('llm_calls', 0)} LLM call(s) · "
                f"{m.get('input_tokens', 0):,} in / {m.get('output_tokens', 0):,} out tokens"
            )
            if m.get("graph_build_ms_one_time"):
                st.caption(
                    f"One-time knowledge graph build: {m['graph_build_ms_one_time'] / 1000:.1f}s "
                    "(excluded from query time)."
                )


def render_individual_answer(exp: dict | None, selected_key: str) -> None:
    """Interface 1 individual answer display for the clicked RAG method box."""
    if not exp or not exp.get("results"):
        return

    by_key = {r["architecture"]: r for r in exp["results"]}
    active_result = by_key.get(selected_key)
    if not active_result:
        return

    cls = ARCHITECTURES.get(selected_key)
    name = cls.name if cls else selected_key
    ev = active_result.get("evaluation") or {}
    pct = ev.get("accuracy_pct")
    m = active_result.get("metrics") or {}
    ret_ms = m.get("retrieval_time_ms", 0.0)
    tot_secs = m.get("total_time_ms", 0.0) / 1000.0
    basis = "AI-Judged Accuracy Score"
    reason = ev.get("ai_judge_reason") or "Evaluated against retrieved evidence."
    bar_w = max(0, min(100, int(pct))) if isinstance(pct, (int, float)) else 0
    pct_text = f"{pct}%" if pct is not None else "N/A"

    left_col, right_col = st.columns([1.45, 1.0], gap="medium")
    with left_col:
        with st.container(border=True):
            st.markdown(
                f'<div class="sec-head">'
                f'<div><div class="insight-kicker">Individual RAG Answer</div>'
                f'<div class="section-title">{html.escape(name)}</div></div>'
                f'<div>{acc_chip(ev)}'
                f'{theme.chip(f"🔍 Retrieve {_fmt_retrieval_time(ret_ms)}", "ret")}'
                f'{theme.chip(f"⏱ Total {tot_secs:.1f}s", "time")}</div>'
                f'</div>'
                f'<div style="font-size:0.84rem;color:#475569;margin-bottom:0.35rem;">'
                f'Question: <b>{html.escape(exp.get("query", ""))}</b></div>',
                unsafe_allow_html=True,
            )

            st.markdown(
                f'<div class="acc-banner">'
                f'<div class="acc-row">'
                f'<div><div class="insight-kicker">Accuracy Score</div>'
                f'<div style="font-size:0.8rem;color:#64748B;">{html.escape(basis)}</div></div>'
                f'<div class="acc-score">{pct_text}</div>'
                f'</div>'
                f'<div class="acc-bar-track"><div class="acc-bar-fill" '
                f'style="width:{bar_w}%;background:{_acc_bar_color(pct)};"></div></div>'
                f'<div style="font-size:0.79rem;color:#475569;margin-top:0.42rem;">{html.escape(reason)}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

            if active_result.get("status") != "completed":
                st.error(f"This method could not finish: {active_result.get('error')}")
            else:
                st.markdown("**Answer**")
                with st.container(border=True):
                    st.markdown(active_result.get("answer") or "_(empty answer)_")

                chunks = active_result.get("retrieved_chunks") or []
                if chunks:
                    with st.expander(f"Retrieved Passages Used ({len(chunks)})", expanded=False):
                        for idx, c in enumerate(chunks, start=1):
                            fname = html.escape(str(c.get("filename", "PDF")))
                            page_no = c.get("page_number", "?")
                            snippet = html.escape(str(c.get("text", ""))[:500])
                            suffix = "..." if len(str(c.get("text", ""))) > 500 else ""
                            st.markdown(
                                f'<div class="passage-card">'
                                f'<div class="passage-head"><span>[{idx}] {fname} · Page {page_no}</span>'
                                f'<span>Rank #{c.get("rank", idx)}</span></div>'
                                f'<div class="passage-body">{snippet}{suffix}</div>'
                                f'</div>',
                                unsafe_allow_html=True,
                            )

    with right_col:
        render_method_insights_panel(selected_key, active_result)


def render_compare_interface(exp: dict | None) -> None:
    """Interface 2: Full comparison of all RAG methods' retrieving timing, total timing, accuracy, and insights."""
    if not exp or not exp.get("results"):
        with st.container(border=True):
            theme.section("Compare All RAG Methods", "No comparison run yet.")
            st.info("Go to Interface 1, upload a PDF, enter your question, and click **Compare All Methods**.")
        return

    results = exp["results"]

    with st.container(border=True):
        st.markdown(
            f'<div class="sec-head">'
            f'<div><div class="insight-kicker">Interface 2 · Side-by-Side Benchmark</div>'
            f'<div class="section-title">All RAG Methods: Retrieving Timing & Accuracy</div>'
            f'<div class="section-sub">Question: “{html.escape(exp.get("query", ""))}”</div></div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        st.markdown(
            '<div class="hint">'
            "Accuracy is an <b>AI-judged score (0–100%)</b> evaluating correctness and grounding against the consensus pool of retrieved passages."
            "</div>",
            unsafe_allow_html=True,
        )
        st.write("")

        completed = [r for r in results if r.get("status") == "completed"]
        scored = [r for r in completed if (r.get("evaluation") or {}).get("accuracy_pct") is not None]
        best_acc = max(scored, key=lambda r: r["evaluation"]["accuracy_pct"]) if scored else None
        fastest_ret = min(completed, key=lambda r: r["metrics"].get("retrieval_time_ms", 0.0)) if completed else None
        fastest_tot = min(completed, key=lambda r: r["metrics"].get("total_time_ms", 0.0)) if completed else None

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Methods Evaluated", f"{len(results)} / {len(ARCHITECTURES)}")
        k2.metric(
            "Top Accuracy",
            f"{best_acc['evaluation']['accuracy_pct']}%" if best_acc else "—",
            best_acc["name"] if best_acc else None,
        )
        k3.metric(
            "Fastest Retrieving",
            _fmt_retrieval_time(fastest_ret["metrics"].get("retrieval_time_ms", 0.0)) if fastest_ret else "—",
            fastest_ret["name"] if fastest_ret else None,
        )
        k4.metric(
            "Fastest Overall",
            f"{fastest_tot['metrics']['total_time_ms'] / 1000:.1f}s" if fastest_tot else "—",
            fastest_tot["name"] if fastest_tot else None,
        )

        st.write("")
        max_ret_ms = max((r["metrics"].get("retrieval_time_ms", 0.0) for r in results), default=1.0) or 1.0

        # Visual Accuracy & Retrieving Timing bars
        for r in results:
            ev = r.get("evaluation") or {}
            pct = ev.get("accuracy_pct")
            m = r.get("metrics") or {}
            ret_ms = m.get("retrieval_time_ms", 0.0)
            tot_s = m.get("total_time_ms", 0.0) / 1000.0
            acc_w = max(0, min(100, int(pct))) if isinstance(pct, (int, float)) else 0
            ret_w = max(4, min(100, round(ret_ms / max_ret_ms * 100))) if ret_ms > 0 else 2
            pct_lbl = f"{pct}%" if pct is not None else "N/A"
            status_lbl = "Done" if r.get("status") == "completed" else "Failed"
            cls = ARCHITECTURES.get(r["architecture"])
            desc = cls.description if cls else ""

            st.markdown(
                f'<div class="cmp-bar-row">'
                f'<div><div class="cmp-label">{html.escape(r["name"])}</div>'
                f'<div class="cmp-sub">{html.escape(desc[:72])}{"..." if len(desc) > 72 else ""}</div></div>'
                f'<div><div style="display:flex;justify-content:space-between;font-size:0.76rem;font-weight:700;">'
                f'<span>Accuracy</span><span>{pct_lbl}</span></div>'
                f'<div class="mini-track"><div class="mini-fill" style="width:{acc_w}%;background:{_acc_bar_color(pct)};"></div></div></div>'
                f'<div><div style="display:flex;justify-content:space-between;font-size:0.76rem;font-weight:700;">'
                f'<span>Retrieving Time</span><span>{_fmt_retrieval_time(ret_ms)}</span></div>'
                f'<div class="mini-track"><div class="mini-fill" style="width:{ret_w}%;background:#4F46E5;"></div></div></div>'
                f'<div style="text-align:right;">'
                f'{theme.chip(f"⏱ {tot_s:.1f}s", "time")}'
                f'<div class="cmp-sub" style="margin-top:0.2rem;">{status_lbl} · '
                f'{m.get("llm_calls", 0)} {"call" if m.get("llm_calls", 0) == 1 else "calls"}</div>'
                f'</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

        st.write("")
        rows = [
            {
                "Method": r["name"],
                "Accuracy %": (r.get("evaluation") or {}).get("accuracy_pct"),
                "Retrieving Time (s)": round(r["metrics"].get("retrieval_time_ms", 0.0) / 1000.0, 3),
                "Generation Time (s)": round(r["metrics"].get("generation_time_ms", 0.0) / 1000.0, 2),
                "Total Time (s)": round(r["metrics"].get("total_time_ms", 0.0) / 1000.0, 2),
                "Retrieval Calls": r["metrics"].get("retrieval_calls", 0),
                "LLM Calls": r["metrics"].get("llm_calls", 0),
                "Status": "Completed" if r["status"] == "completed" else "Failed",
            }
            for r in results
        ]
        st.dataframe(
            pd.DataFrame(rows),
            hide_index=True,
            width="stretch",
            column_config={
                "Accuracy %": st.column_config.ProgressColumn(
                    "Accuracy %", min_value=0, max_value=100, format="%d%%"
                ),
                "Retrieving Time (s)": st.column_config.NumberColumn("Retrieving Time (s)", format="%.3f s"),
                "Generation Time (s)": st.column_config.NumberColumn("Generation Time (s)", format="%.2f s"),
                "Total Time (s)": st.column_config.NumberColumn("Total Time (s)", format="%.2f s"),
            },
        )

    st.write("")
    theme.section("Detailed Answers, Retrieving Steps & Method Descriptions", "Inspect each method's generated answer, insights, and retrieved passages.")

    for r in results:
        key = r["architecture"]
        cls = ARCHITECTURES.get(key)
        meta = METHOD_INSIGHTS.get(key, {})
        m = r.get("metrics") or {}
        ret_ms = m.get("retrieval_time_ms", 0.0)
        tot_s = m.get("total_time_ms", 0.0) / 1000.0
        desc = cls.description if cls else ""

        with st.container(border=True):
            st.markdown(
                f'<div class="sec-head">'
                f'<div><div class="section-title">{html.escape(r["name"])} '
                f'<span class="chip active-pill">{html.escape(meta.get("badge", "RAG"))}</span></div>'
                f'<div class="section-sub">{html.escape(desc)}</div></div>'
                f'<div>{acc_chip(r.get("evaluation"))}'
                f'{theme.chip(f"🔍 Retrieve {_fmt_retrieval_time(ret_ms)}", "ret")}'
                f'{theme.chip(f"⏱ Total {tot_s:.1f}s", "time")}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

            if r.get("status") != "completed":
                st.error(f"This method could not finish: {r.get('error')}")
                continue

            st.markdown(r.get("answer") or "_(empty answer)_")

            with st.expander("Insights, Retrieving Breakdown & Passages"):
                st.caption(
                    f"Retrieving: {_fmt_retrieval_time(ret_ms)} ({m.get('retrieval_calls', 0)} retrieval call(s)) · "
                    f"Generation: {m.get('generation_time_ms', 0.0) / 1000:.2f}s · "
                    f"{m.get('llm_calls', 0)} LLM call(s) · "
                    f"{m.get('input_tokens', 0):,} tokens in / {m.get('output_tokens', 0):,} out"
                )
                if m.get("retrieval_steps_ms"):
                    steps_str = " · ".join(
                        f"{k.replace('retrieval_', '').replace('_', ' ')}: {_fmt_retrieval_time(v)}"
                        for k, v in m["retrieval_steps_ms"].items()
                    )
                    st.caption(f"Retrieval steps — {steps_str}")
                if m.get("graph_build_ms_one_time"):
                    st.caption(f"One-time document map build: {m['graph_build_ms_one_time'] / 1000:.1f}s (excluded from query time).")
                if (r.get("evaluation") or {}).get("ai_judge_reason"):
                    st.caption(f"Judge's note: {r['evaluation']['ai_judge_reason']}")
                for d in r.get("decisions") or []:
                    st.markdown(f"- {d}")
                if r.get("retrieved_chunks"):
                    st.markdown("**Passages retrieved**")
                    for i, c in enumerate(r["retrieved_chunks"], start=1):
                        st.markdown(f"**[{i}] {c['filename']} · page {c['page_number']}**")
                        st.caption(c["text"][:450] + ("..." if len(c["text"]) > 450 else ""))
