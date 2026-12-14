"""Streamlit UI for the Multi-Step Agentic Code Reviewer with Failure Recovery."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src.benchmark import HISTORICAL_BENCHMARK_COMMITS, SAMPLE_DIFFS, run_benchmark
from src.diff_parser import DiffParseError
from src.local_oss_llm import LocalOSSLLM, OSSModelConfig, list_local_models
from src.reviewer_agent import AgenticReviewer
from src.schemas import FindingCategory, FinalReviewReport, ReviewFinding, Severity

st.set_page_config(
    page_title="Agentic Code Reviewer",
    page_icon=":material/security:",
    layout="wide",
)

SEVERITY_BADGE_COLOR: dict[Severity, str] = {
    Severity.CRITICAL: "red",
    Severity.HIGH: "orange",
    Severity.MEDIUM: "yellow",
    Severity.LOW: "blue",
    Severity.INFO: "gray",
}

PRESET_HF_MODELS = [
    "Qwen/Qwen2.5-Coder-1.5B-Instruct",
    "Qwen/Qwen2.5-Coder-7B-Instruct",
    "deepseek-ai/deepseek-coder-1.3b-instruct",
]


@st.cache_resource(max_entries=2)
def get_cached_llm(
    model_name_or_path: str,
    use_4bit: bool,
    fault_injection_rate: float,
) -> LocalOSSLLM:
    """Cache the OSS LLM wrapper across reruns."""
    cfg = OSSModelConfig(
        model_name_or_path=model_name_or_path,
        use_4bit_quantization=use_4bit,
        fault_injection_rate=fault_injection_rate,
    )
    return LocalOSSLLM(cfg)


def _init_session_state() -> None:
    if "review_report" not in st.session_state:
        st.session_state["review_report"] = None
    if "benchmark_summary" not in st.session_state:
        st.session_state["benchmark_summary"] = None
    if "diff_text" not in st.session_state:
        st.session_state["diff_text"] = next(iter(SAMPLE_DIFFS.values()))


def _build_reviewer_from_sidebar() -> tuple[AgenticReviewer, str]:
    with st.sidebar:
        st.header("Reviewer configuration", divider="gray")

        backend_choice = st.segmented_control(
            "Inference mode",
            options=["Static Fallback", "Local / HF OSS LLM"],
            default="Static Fallback",
            key="backend_choice",
            help="Static Fallback runs the deterministic AST/Regex engine with zero model download.",
        )
        use_llm = backend_choice == "Local / HF OSS LLM"

        local_models = list_local_models()
        model_options = local_models + [
            m for m in PRESET_HF_MODELS if m not in local_models
        ]
        selected_model = st.selectbox(
            "Open-source coding model",
            options=model_options,
            index=0,
            key="selected_model",
            disabled=not use_llm,
            help="Models in ./models/ are detected automatically; HF IDs download on demand.",
        )

        custom_model = st.text_input(
            "Custom model path or HF repo ID",
            value="",
            placeholder="e.g. ./models/Qwen2.5-Coder-1.5B-Instruct",
            key="custom_model",
            disabled=not use_llm,
        )
        model_ref = custom_model.strip() or selected_model

        use_4bit = st.toggle(
            "Enable 4-bit NF4 quantization (CUDA)",
            value=True,
            key="use_4bit",
            disabled=not use_llm,
        )

        st.subheader("Failure recovery", divider="gray")
        max_retries = st.slider(
            "Max LLM retries per chunk",
            min_value=0,
            max_value=3,
            value=2,
            key="max_retries",
        )
        fault_rate = st.slider(
            "Fault injection rate (demo)",
            min_value=0.0,
            max_value=1.0,
            value=0.0,
            step=0.1,
            key="fault_rate",
            disabled=not use_llm,
            help="Simulates malformed LLM JSON to demonstrate retry and AST/Regex fallback.",
        )

        st.caption(
            f"Local models found in `./models/`: **{len(local_models)}**"
        )

    if use_llm:
        llm = get_cached_llm(model_ref, use_4bit, fault_rate)
        return (
            AgenticReviewer(llm=llm, use_llm=True, max_retries=max_retries),
            model_ref,
        )
    return (
        AgenticReviewer(llm=None, use_llm=False, max_retries=max_retries),
        "Deterministic AST/Regex Fallback Engine",
    )


def _render_finding_card(finding: ReviewFinding) -> None:
    badge_color = SEVERITY_BADGE_COLOR.get(finding.severity, "gray")
    with st.container(border=True):
        header_cols = st.columns([6, 2, 2], vertical_alignment="center")
        with header_cols[0]:
            st.markdown(f"**{finding.title}**")
        with header_cols[1]:
            st.badge(
                f"{finding.severity.value}",
                color=badge_color,
            )
        with header_cols[2]:
            st.badge(
                f"{finding.category.value} · {finding.source.upper()}",
                color="gray",
            )

        st.caption(
            f"`{finding.file_path}` · Line `{finding.line_number}` · "
            f"Confidence `{finding.confidence:.0%}`"
        )
        st.write(finding.description)
        if finding.code_snippet:
            st.code(finding.code_snippet, language="python")
        st.info(finding.recommendation, title="Recommended fix", icon=":material/build:")


def _render_telemetry_section(report: FinalReviewReport) -> None:
    with st.expander(
        "Failure recovery telemetry",
        expanded=False,
        icon=":material/healing:",
    ):
        step_rows = [
            {
                "Step": t.step_name,
                "Category": t.category.value,
                "Chunks": t.chunks_processed,
                "LLM Attempts": t.llm_attempts,
                "Retries": t.retries,
                "Fallbacks": t.fallbacks,
                "Findings": t.findings_count,
                "Duration (ms)": t.duration_ms,
                "Fallback Used": "Yes" if t.used_fallback else "No",
            }
            for t in report.step_telemetry
        ]
        st.dataframe(
            pd.DataFrame(step_rows),
            width="stretch",
            hide_index=True,
            alt="Per-step agentic execution and fallback telemetry",
        )

        if report.recovery_events:
            event_rows = [
                {
                    "Step": e.step_name,
                    "Chunk": e.chunk_index,
                    "Attempt": e.attempt,
                    "Status": e.status,
                    "Error Type": e.error_type or "—",
                    "Detail": e.detail,
                    "Latency (ms)": e.latency_ms,
                }
                for e in report.recovery_events
            ]
            st.dataframe(
                pd.DataFrame(event_rows),
                width="stretch",
                hide_index=True,
                alt="Detailed recovery and fallback event log",
            )


def _render_review_tab(reviewer: AgenticReviewer) -> None:
    st.subheader("Unified Git diff input")

    input_cols = st.columns([3, 2], vertical_alignment="bottom")
    with input_cols[0]:
        sample_name = st.selectbox(
            "Load sample diff",
            options=["Custom input"] + list(SAMPLE_DIFFS.keys()),
            index=1,
            key="sample_diff_selector",
        )
    with input_cols[1]:
        uploaded_file = st.file_uploader(
            "Upload .diff or .patch file",
            type=["diff", "patch", "txt"],
            key="diff_uploader",
        )

    if uploaded_file is not None:
        st.session_state["diff_text"] = uploaded_file.getvalue().decode(
            "utf-8", errors="replace"
        )
    elif sample_name != "Custom input" and sample_name in SAMPLE_DIFFS:
        st.session_state["diff_text"] = SAMPLE_DIFFS[sample_name]

    diff_input = st.text_area(
        "Unified Git diff",
        value=st.session_state["diff_text"],
        height=240,
        key="diff_text_area",
        help="Paste output from `git diff` with @@ hunk headers.",
    )

    run_clicked = st.button(
        "Run 4-step review",
        type="primary",
        icon=":material/play_arrow:",
        key="run_review_btn",
    )

    if run_clicked:
        try:
            with st.status("Running 4-step agentic review...", expanded=True) as status:
                def _on_step(idx: int, total: int, name: str) -> None:
                    if idx < total:
                        status.write(f"Executing {name} ({idx + 1}/{total})...")
                    else:
                        status.update(
                            label="4-step review complete",
                            state="complete",
                            expanded=False,
                        )

                report = reviewer.review_diff(diff_input, progress_callback=_on_step)
                st.session_state["review_report"] = report
        except DiffParseError as exc:
            st.error(str(exc), title="Invalid unified diff", icon=":material/error:")

    report: FinalReviewReport | None = st.session_state.get("review_report")
    if report is None:
        return

    st.divider()
    st.subheader("Review summary")
    st.write(report.summary)

    kpi_cols = st.columns(4)
    kpi_cols[0].metric("Overall risk score", f"{report.overall_risk_score} / 100")
    kpi_cols[1].metric("Total findings", len(report.findings))
    kpi_cols[2].metric("Backend mode", report.backend_mode.replace("_", " "))
    kpi_cols[3].metric("Step fallback rate", f"{report.fallback_rate():.0%}")

    _render_telemetry_section(report)

    st.subheader("Findings")
    filter_cols = st.columns([2, 2, 1], vertical_alignment="bottom")
    with filter_cols[0]:
        selected_categories = st.pills(
            "Filter by category",
            options=[c.value for c in FindingCategory],
            selection_mode="multi",
            default=[c.value for c in FindingCategory],
            key="filter_categories",
        )
    with filter_cols[1]:
        selected_severities = st.pills(
            "Filter by severity",
            options=[s.value for s in Severity],
            selection_mode="multi",
            default=[s.value for s in Severity],
            key="filter_severities",
        )
    with filter_cols[2]:
        view_mode = st.segmented_control(
            "Display",
            options=["Cards", "Table"],
            default="Cards",
            key="findings_view_mode",
        )

    filtered = [
        f
        for f in report.findings
        if f.category.value in selected_categories
        and f.severity.value in selected_severities
    ]

    if not filtered:
        st.info(
            "No findings match the active category and severity filters.",
            icon=":material/check_circle:",
        )
    elif view_mode == "Table":
        table_df = pd.DataFrame(
            [
                {
                    "Severity": f.severity.value,
                    "Category": f.category.value,
                    "File": f.file_path,
                    "Line": f.line_number,
                    "Title": f.title,
                    "Source": f.source.upper(),
                    "Confidence": f.confidence,
                    "Recommendation": f.recommendation,
                }
                for f in filtered
            ]
        )
        st.dataframe(
            table_df,
            width="stretch",
            hide_index=True,
            alt="Filtered code review findings table",
        )
    else:
        for finding in filtered:
            _render_finding_card(finding)

    st.download_button(
        "Download JSON report",
        data=report.model_dump_json(indent=2),
        file_name=f"review_report_{report.report_id}.json",
        mime="application/json",
        icon=":material/download:",
        key="download_report_btn",
    )


def _render_benchmark_tab(reviewer: AgenticReviewer) -> None:
    st.subheader("Historical open-source bug-fix benchmark")
    st.write(
        f"Evaluates TP, FP, FN, Precision, Recall, and F1 across "
        f"**{len(HISTORICAL_BENCHMARK_COMMITS)}** curated bug-fix commits."
    )

    if st.button(
        "Run historical benchmark",
        type="primary",
        icon=":material/analytics:",
        key="run_benchmark_btn",
    ):
        with st.spinner("Evaluating historical commits..."):
            st.session_state["benchmark_summary"] = run_benchmark(reviewer)

    summary = st.session_state.get("benchmark_summary")
    if summary is None:
        st.info(
            "Click 'Run historical benchmark' to evaluate Precision, Recall, and Fallback Rate.",
            icon=":material/info:",
        )
        return

    m_cols = st.columns(5)
    m_cols[0].metric("Micro Precision", f"{summary.micro_precision:.1%}")
    m_cols[1].metric("Micro Recall", f"{summary.micro_recall:.1%}")
    m_cols[2].metric("Micro F1", f"{summary.micro_f1:.1%}")
    m_cols[3].metric("Avg Fallback Rate", f"{summary.avg_fallback_rate:.0%}")
    m_cols[4].metric("Total Latency", f"{summary.total_latency_ms:.1f} ms")

    df = pd.DataFrame(
        [
            {
                "Commit": r.commit_id,
                "Repository": r.repo,
                "Title": r.title,
                "Expected": r.expected_count,
                "Predicted": r.predicted_count,
                "TP": r.tp,
                "FP": r.fp,
                "FN": r.fn,
                "Precision": r.precision,
                "Recall": r.recall,
                "F1": r.f1,
                "Fallback Rate": r.fallback_rate,
                "Latency (ms)": r.latency_ms,
            }
            for r in summary.results
        ]
    )

    melted = df.melt(
        id_vars=["Commit"],
        value_vars=["Precision", "Recall", "F1"],
        var_name="Metric",
        value_name="Score",
    )
    fig = px.bar(
        melted,
        x="Commit",
        y="Score",
        color="Metric",
        barmode="group",
        range_y=[0, 1.05],
        title="Precision, Recall, and F1 per benchmark commit",
    )
    st.plotly_chart(
        fig,
        width="stretch",
        alt="Grouped bar chart of Precision, Recall, and F1 across benchmark commits",
    )

    st.dataframe(
        df,
        width="stretch",
        hide_index=True,
        alt="Detailed historical benchmark evaluation metrics",
    )


def main() -> None:
    _init_session_state()

    st.title("Multi-Step Agentic Code Reviewer")
    st.caption(
        "4-step open-source diff reviewer (Security, Error Handling, Missing Tests, "
        "Suggestions) with Pydantic validation and deterministic AST/Regex failure recovery."
    )

    reviewer, _ = _build_reviewer_from_sidebar()

    review_tab, benchmark_tab = st.tabs(["Code review", "Historical benchmark"])
    with review_tab:
        _render_review_tab(reviewer)
    with benchmark_tab:
        _render_benchmark_tab(reviewer)


main()
