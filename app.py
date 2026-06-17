import streamlit as st
import pandas as pd
from anomaly_detector import detect_anomalies
from data_generator import generate_claims_data

st.set_page_config(
    page_title="Claims Anomaly Detector",
    page_icon="🔍",
    layout="wide"
)

st.title("🔍 Insurance Claims Anomaly Detector")
st.caption("ML + Rules + LLM — three layers of anomaly detection")

# Sidebar
st.sidebar.header("Settings")
use_llm = st.sidebar.toggle(
    "LLM Explanations",
    value=True,
    help="Uses Groq API to explain each anomaly. Disable for faster results."
)
st.sidebar.markdown("---")
st.sidebar.markdown("**Detection layers:**")
st.sidebar.markdown("✅ Rule-based checks")
st.sidebar.markdown("✅ Isolation Forest ML")
if use_llm:
    st.sidebar.markdown("✅ LLM explanations (Groq)")
else:
    st.sidebar.markdown("⏸️ LLM explanations (disabled)")

# Initialize session state
if "df" not in st.session_state:
    st.session_state.df = None
if "results" not in st.session_state:
    st.session_state.results = None

# Load data options
col1, col2 = st.columns(2)

with col1:
    uploaded_file = st.file_uploader(
        "Upload claims CSV file",
        type=["csv"]
    )
    if uploaded_file is not None:
        st.session_state.df = pd.read_csv(uploaded_file)
        st.session_state.results = None

with col2:
    st.write("")
    st.write("")
    if st.button("🔄 Generate sample claims data"):
        generate_claims_data()
        st.session_state.df = pd.read_csv("claims_data.csv")
        st.session_state.results = None
        st.success("115 sample claims loaded")

# Show data if loaded
if st.session_state.df is not None:
    df = st.session_state.df

    st.subheader("📊 Claims Data")
    st.dataframe(df, width='stretch')
    st.info(f"Total claims: {len(df)}")

    # Run detection button
    if st.button("🔍 Run Anomaly Detection", type="primary"):
        with st.spinner("Analyzing claims..."):
            st.session_state.results = detect_anomalies(
                df, use_llm=use_llm
            )

# Show results if available
if st.session_state.results is not None:
    results = st.session_state.results

    if len(results) == 0:
        st.success("✅ No anomalies detected")
    else:
        # Metrics
        st.subheader("📈 Detection Summary")
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Claims", len(df))
        with col2:
            st.metric("Anomalies Found", len(results))
        with col3:
            st.metric(
                "Anomaly Rate",
                f"{len(results)/len(df)*100:.1f}%"
            )
        with col4:
            high_count = len(results[results["severity"] == "HIGH"])
            st.metric("High Severity", high_count)

        # Results by severity
        st.subheader("🚨 Flagged Claims")
        for severity, icon in [("HIGH", "🔴"), ("MEDIUM", "🟡"), ("LOW", "🟢")]:
            severity_df = results[results["severity"] == severity]
            if len(severity_df) > 0:
                with st.expander(
                    f"{icon} {severity} — {len(severity_df)} claims",
                    expanded=(severity == "HIGH")
                ):
                    for _, row in severity_df.iterrows():
                        st.markdown(f"**Claim ID:** {row['claim_id']}")
                        st.markdown(
                            f"**Amount:** Rs {row['amount']:,.2f} | "
                            f"**Type:** {row['claim_type']} | "
                            f"**Location:** {row['location']}"
                        )
                        st.markdown(
                            f"**Detection:** {row['detection_method']}"
                        )
                        st.markdown(f"**Flags:** `{row['rule_flags']}`")
                        if use_llm and "llm_explanation" in row:
                            st.info(
                                f"🤖 **LLM Analysis:** {row['llm_explanation']}"
                            )
                        st.markdown("---")

        # Full table
        st.subheader("📋 Full Report")
        st.dataframe(
            results[[
                "claim_id", "severity", "detection_method",
                "amount", "claim_type", "rule_flags",
                "ml_anomaly_score"
            ]],
            width='stretch'
        )

        # Download
        csv = results.to_csv(index=False)
        st.download_button(
            label="📥 Download Report CSV",
            data=csv,
            file_name="anomaly_report.csv",
            mime="text/csv"
        )