"""Streamlit page that presents the core AquaPU system architecture."""

import streamlit as st

st.set_page_config(
    page_title="Project Architecture · AquaPU Copilot",
    page_icon="🏗️",
    layout="wide",
)

st.title("Project Architecture")
st.caption(
    "Core technologies, functional boundaries, and the evidence-to-release data flow."
)

st.markdown(
    """
    <style>
    .architecture-shell {
        padding: 1.5rem;
        border: 1px solid #d8dee8;
        border-radius: 1.25rem;
        background: linear-gradient(180deg, #f8fafc 0%, #f3f6fa 100%);
        color: #172033;
    }
    .architecture-node {
        max-width: 760px;
        margin: 0 auto;
        padding: 1rem 1.25rem;
        border: 2px solid #26364d;
        border-radius: 0.8rem;
        background: #ffffff;
        text-align: center;
        box-shadow: 0 6px 18px rgba(29, 47, 74, 0.07);
    }
    .architecture-node strong {
        display: block;
        margin-bottom: 0.35rem;
        color: #005a8d;
        font-size: 1.18rem;
    }
    .architecture-node span {
        color: #4d5a6c;
        line-height: 1.55;
    }
    .architecture-arrow {
        padding: 0.35rem 0;
        color: #526174;
        text-align: center;
        font-weight: 600;
        line-height: 1.35;
    }
    .architecture-arrow b {
        display: block;
        color: #005a8d;
        font-size: 1.5rem;
        line-height: 1;
    }
    .architecture-branches {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 0.9rem;
        margin-top: 0.4rem;
    }
    .architecture-card {
        min-height: 145px;
        padding: 1rem;
        border: 1px solid #b9c6d7;
        border-top: 4px solid #005a8d;
        border-radius: 0.75rem;
        background: #ffffff;
    }
    .architecture-card h4 {
        margin: 0 0 0.45rem;
        color: #172033;
        font-size: 1rem;
    }
    .architecture-card p {
        margin: 0;
        color: #5b6676;
        font-size: 0.9rem;
        line-height: 1.5;
    }
    .flow-row {
        display: flex;
        align-items: stretch;
        gap: 0.45rem;
        overflow-x: auto;
        padding: 0.4rem 0 0.8rem;
    }
    .flow-step {
        min-width: 145px;
        flex: 1;
        padding: 0.8rem;
        border: 1px solid #d2dbe7;
        border-radius: 0.7rem;
        background: #ffffff;
        color: #26364d;
        text-align: center;
        font-size: 0.9rem;
        font-weight: 600;
    }
    .flow-separator {
        display: flex;
        align-items: center;
        color: #005a8d;
        font-size: 1.25rem;
        font-weight: 700;
    }
    @media (max-width: 900px) {
        .architecture-branches {
            grid-template-columns: repeat(2, minmax(0, 1fr));
        }
    }
    @media (max-width: 560px) {
        .architecture-branches {
            grid-template-columns: 1fr;
        }
    }
    </style>

    <div class="architecture-shell">
      <div class="architecture-node">
        <strong>User Browser</strong>
        <span>Direct IP/port access or a reverse proxy</span>
      </div>
      <div class="architecture-arrow"><b>↓</b>HTTP</div>
      <div class="architecture-node">
        <strong>Streamlit Web Application</strong>
        <span>
          Upload · Extraction Review · Experiment Explorer · Analytics ·
          Evidence-backed Design · Reports · RAG Assistant
        </span>
      </div>
      <div class="architecture-arrow"><b>↓</b>REST / JSON · /api/v1</div>
      <div class="architecture-node">
        <strong>FastAPI + Python Services</strong>
        <span>
          Document Processing · Literature Pipeline · Validation · Review Gates ·
          Formal Release · Search · RAG Orchestration
        </span>
      </div>
      <div class="architecture-arrow"><b>↓</b>Controlled service boundaries</div>
      <div class="architecture-branches">
        <div class="architecture-card">
          <h4>SQLite + SQLModel</h4>
          <p>Formal structured entities, metadata, lineage, jobs, and releases.</p>
        </div>
        <div class="architecture-card">
          <h4>ChromaDB · 384 dimensions</h4>
          <p>Semantic retrieval over real full text and released formal entities.</p>
        </div>
        <div class="architecture-card">
          <h4>Append-only Artifacts</h4>
          <p>Sources, evidence, raw captures, checkpoints, reviews, and reports.</p>
        </div>
        <div class="architecture-card">
          <h4>DeepSeek API</h4>
          <p>Bounded extraction, semantic relations, and review suggestions.</p>
        </div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.subheader("Evidence-to-release flow")
st.markdown(
    """
    <div class="flow-row">
      <div class="flow-step">PDF / DOCX<br>Upload</div>
      <div class="flow-separator">→</div>
      <div class="flow-step">Parse Sections,<br>Tables & Evidence</div>
      <div class="flow-separator">→</div>
      <div class="flow-step">DeepSeek<br>Extraction</div>
      <div class="flow-separator">→</div>
      <div class="flow-step">Python<br>Validation</div>
      <div class="flow-separator">→</div>
      <div class="flow-step">AI / Human<br>Review</div>
      <div class="flow-separator">→</div>
      <div class="flow-step">Formal Release +<br>Unresolved Sidecar</div>
      <div class="flow-separator">→</div>
      <div class="flow-step">Search · Analytics<br>RAG</div>
    </div>
    """,
    unsafe_allow_html=True,
)

technology_column, data_column, safety_column = st.columns(3)
with technology_column:
    st.markdown("### Core technologies")
    st.markdown(
        "- **Frontend:** Streamlit\n"
        "- **API:** FastAPI\n"
        "- **Contracts:** Pydantic + SQLModel\n"
        "- **AI provider:** DeepSeek\n"
        "- **Deployment:** Docker Compose"
    )
with data_column:
    st.markdown("### Data products")
    st.markdown(
        "- Canonical Samples\n"
        "- FormulationFacts and ProcedureSteps\n"
        "- TestMethods and Measurements\n"
        "- EvidenceAnchors and lineage\n"
        "- Explicit unresolved/quarantine records"
    )
with safety_column:
    st.markdown("### Release boundary")
    st.markdown(
        "- Raw response captured before parsing\n"
        "- Evidence and schema validation\n"
        "- Human-review fields remain authoritative\n"
        "- Missing values are never invented\n"
        "- Only reviewed entities enter formal release"
    )

st.info(
    "DeepSeek output is advisory until deterministic validation and the configured "
    "review/release gates have completed. Unresolved evidence remains visible but is "
    "not published as a formal fact."
)
