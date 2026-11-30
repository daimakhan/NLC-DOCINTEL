import streamlit as st
import tempfile
import os
from pathlib import Path
import backend
from PIL import Image
# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(page_title="NLC Document Analyzer", page_icon="📄", layout="wide")

# ---------------- NLC THEME ----------------

st.markdown(
    """
<style>

/* Main application */

.stApp {
    background-color: #F7F7F7;
    color: #202020;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1250px;
}

/* General text visibility */

.stApp p,
.stApp label,
.stApp span,
.stApp li {
    color: #202020;
}

.stMarkdown h1,
.stMarkdown h2,
.stMarkdown h3 {
    color: #202020 !important;
}

/* Header */

.nlc-header {
    background-color: #ED7620;
    padding: 22px 28px;
    border-radius: 10px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 25px;
}

.nlc-logo {
    color: white;
    font-size: 38px;
    font-weight: 900;
    letter-spacing: 2px;
    background-color: #202020;
    padding: 5px 15px;
    border-radius: 7px;
}

.nlc-header-text {
    color: white;
    font-size: 25px;
    font-weight: 700;
}

/* Welcome section */

.welcome-card {
    background-color: #FFFFFF;
    border: 1px solid #E2E2E2;
    border-left: 6px solid #ED7620;
    padding: 25px;
    border-radius: 10px;
    margin-bottom: 25px;
}

.welcome-card h1 {
    color: #202020 !important;
    font-size: 32px;
}

.welcome-card p {
    color: #555555 !important;
    font-size: 16px;
}

/* Section headings */

.section-heading {
    color: #202020 !important;
    font-size: 23px;
    font-weight: 700;
    margin-top: 25px;
    margin-bottom: 15px;
}

/* Information cards */

.info-card {
    background-color: #FFFFFF;
    padding: 18px;
    border-radius: 9px;
    border: 1px solid #DDDDDD;
    border-left: 4px solid #ED7620;
    margin-bottom: 12px;
    min-height: 85px;
}

.info-label {
    color: #555555 !important;
    font-size: 13px;
    margin-bottom: 8px;
}

.info-value {
    color: #202020 !important;
    font-size: 16px;
    font-weight: 700;
    overflow-wrap: anywhere;
}

/* Upload area */

[data-testid="stFileUploader"] {
    background-color: #FFFFFF;
    padding: 20px;
    border: 2px dashed #ED7620;
    border-radius: 10px;
}

[data-testid="stFileUploader"] label,
[data-testid="stFileUploader"] section,
[data-testid="stFileUploader"] small,
[data-testid="stFileUploader"] span {
    color: #202020 !important;
}

[data-testid="stFileUploader"] button {
    background-color: #ED7620 !important;
    color: #FFFFFF !important;
    border: none !important;
}

/* Buttons */

div.stButton > button {
    background-color: #ED7620 !important;
    color: #FFFFFF !important;
    border: none;
    border-radius: 7px;
    padding: 12px 20px;
    font-size: 16px;
    font-weight: 700;
    width: 100%;
}

div.stDownloadButton > button {
    background-color: #ED7620 !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 7px;
    width: 100%;
    font-weight: bold;
}

div.stDownloadButton > button:hover {
    background-color: #D65F12 !important;
    color: #FFFFFF !important;
}
/* Metrics */

[data-testid="stMetric"] {
    background-color: #FFFFFF;
    padding: 17px;
    border: 1px solid #DDDDDD;
    border-top: 4px solid #ED7620;
    border-radius: 9px;
}

[data-testid="stMetricLabel"],
[data-testid="stMetricValue"] {
    color: #202020 !important;
}

/* Sidebar */

[data-testid="stSidebar"] {
    background-color: #FFFFFF;
    border-right: 1px solid #DDDDDD;
}

[data-testid="stSidebar"] p,
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: #202020 !important;
}

/* Report note */

.report-note {
    background-color: #FFF0E5;
    padding: 17px;
    border-left: 5px solid #ED7620;
    border-radius: 8px;
    color: #292929 !important;
    margin-top: 15px;
}

/* Image comparison headings */

.image-heading {
    background-color: #202020;
    color: #FFFFFF !important;
    text-align: center;
    padding: 12px;
    border-radius: 7px;
    font-size: 18px;
    font-weight: 700;
    margin-bottom: 12px;
}

/* Footer */

.footer {
    text-align: center;
    color: #666666 !important;
    padding: 15px;
    font-size: 13px;
}

</style>
""",
    unsafe_allow_html=True,
)


# ---------------- HELPER FUNCTIONS ----------------


def format_label(key):
    return str(key).replace("_", " ").title()


def format_value(value):
    if value is None or value == "":
        return "Not available"

    if isinstance(value, (list, tuple)):
        return ", ".join(str(item) for item in value)

    if isinstance(value, dict):
        return "; ".join(f"{format_label(k)}: {v}" for k, v in value.items())

    return str(value)


def display_report_details(details):

    if not isinstance(details, dict):
        st.write(format_value(details))
        return

    if not details:
        st.info("No document information available.")
        return

    items = list(details.items())

    for i in range(0, len(items), 2):
        cols = st.columns(2)

        for j in range(2):
            if i + j < len(items):
                key, value = items[i + j]

                with cols[j]:
                    st.markdown(
                        f"""
                        <div class="info-card">
                            <div class="info-label">
                                {format_label(key)}
                            </div>
                            <div class="info-value">
                                {format_value(value)}
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )


# ---------------- SIDEBAR ----------------

with st.sidebar:
    # Official NLC Logo
    st.image("nlc_logo.png", use_container_width=True)

    st.markdown(
        """
        <h3 style="
            color: #202020;
            text-align: center;
            margin-top: 10px;
        ">
            NLC DOCINTEL
        </h3>
        <p style="
            color: #555555;
            text-align: center;
            font-size: 14px;
        ">
            Enterprise AI Document Intelligence Platform
        </p>
        """,
        unsafe_allow_html=True,
    )

    st.divider()

    st.markdown(
        """
        <h4 style="color:#ED7620;">Supported Formats</h4>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
    <p style="color:#202020;">📄 PDF Documents</p>
    <p style="color:#202020;">📝 Word Documents</p>
    <p style="color:#202020;">🖼️ Images</p>
    """,
        unsafe_allow_html=True,
    )

    st.divider()

    st.markdown(
        """
        <h4 style="color:#ED7620;">Analysis Methods</h4>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
    <p style="color:#202020;">• AI Image Detection</p>
    <p style="color:#202020;">• Metadata Analysis</p>
    <p style="color:#202020;">• Structural Analysis</p>
    """,
        unsafe_allow_html=True,
    )

    st.divider()

    st.markdown(
        """
        <p style="
            color:#777777;
            text-align:center;
            font-size:12px;
        ">
            National Logistics Corporation<br>
            NLC DOCINTEL| Internship Project| DaimaKhan
        </p>
        """,
        unsafe_allow_html=True,
    )


# ---------------- MAIN HEADER ----------------

logo_col, title_col = st.columns([2, 4])

with logo_col:
    st.image("nlc_logo.png", width=400)

with title_col:
    st.markdown(
        """
        <div style="
            background-color: #ED7620;
            padding: 35px 15px;
            border-radius: 8px;
            text-align: center;
            margin-top: 5px;
        ">
            <h1 style="
                color: white;
                font-size: 32px;
                margin: 0;
                font-weight: 800;
                white-space: nowrap;
            ">
                NLC DOCINTEL
            </h1>
            <p style="
                color: white;
                font-size: 15px;
                margin: 8px 0 0 0;
            ">
                Enterprise AI Document Intelligence Platform
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ---------------- FILE UPLOAD ----------------

st.markdown(
    '<div class="section-heading">Upload Your File</div>', unsafe_allow_html=True
)

st.write("Choose a document or image from your computer to begin the analysis.")

uploaded_file = st.file_uploader(
    "Select your file (PDF, DOC, DOCX, JPG, PNG)",
    type=["jpg", "jpeg", "png", "bmp", "tif", "tiff", "webp", "pdf", "doc", "docx"],
)


# ---------------- FILE ANALYSIS ----------------

if uploaded_file is not None:
    st.success(f"Selected File: {uploaded_file.name}")

    if st.button("ANALYZE FILE"):
        temp_path = None

        try:
            suffix = Path(uploaded_file.name).suffix

            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp:
                temp.write(uploaded_file.getvalue())
                temp_path = temp.name

            with st.spinner("Analyzing your file..."):
                result = backend.analyze_file(temp_path)

            st.success("Analysis completed successfully!")

            # ---------------- FILE INFORMATION ----------------

            st.markdown(
                '<div class="section-heading">File Information</div>',
                unsafe_allow_html=True,
            )

            file_col1, file_col2 = st.columns(2)

            with file_col1:
                st.metric("File Name", result["file_name"])

            with file_col2:
                st.metric("File Type", result["file_type"])

            st.divider()

            # ---------------- IMAGE ANALYSIS ----------------

            if result["file_type"] == "IMAGE":
                ai = result["ai_analysis"]

                st.markdown(
                    '<div class="section-heading">AI Analysis Report</div>',
                    unsafe_allow_html=True,
                )

                col1, col2, col3 = st.columns(3)

                with col1:
                    st.metric("Prediction", ai["classification"])

                with col2:
                    st.metric(
                        "Edited Probability", f"{ai['edited_probability'] * 100:.2f}%"
                    )

                with col3:
                    st.metric("Confidence", f"{ai['confidence'] * 100:.2f}%")

                st.metric("Suspicious Area", f"{ai['suspicious_area_percentage']:.2f}%")

                # ---------------- IMAGE COMPARISON ----------------

                st.markdown(
                    '<div class="section-heading">Image Comparison</div>',
                    unsafe_allow_html=True,
                )

                original_col, edited_col = st.columns(2)

                with original_col:
                    st.markdown(
                        '<div class="image-heading">Original / Uploaded Image</div>',
                        unsafe_allow_html=True,
                    )

                    st.image(uploaded_file.getvalue(), use_container_width=True)

                with edited_col:
                    st.markdown(
                        '<div class="image-heading">AI Detection Result</div>',
                        unsafe_allow_html=True,
                    )

                    st.image(ai["highlighted_image"], use_container_width=True)

                st.info(
                    "The AI Detection Result shows suspicious regions "
                    "highlighted by the U-Net model. It is not a "
                    "separately edited version of the original image."
                )

            # ---------------- PDF / WORD REPORT ----------------

            else:
                metadata = result["metadata_analysis"]

                details = metadata.get("details", {})
                signs = metadata.get("signs", [])

                st.markdown(
                    '<div class="section-heading">Document Analysis Report</div>',
                    unsafe_allow_html=True,
                )

                st.subheader("1. Document Information")

                display_report_details(details)

                st.subheader("2. Editing Indicators")

                if signs:
                    for sign in signs:
                        st.warning(f"⚠️ {sign}")

                else:
                    st.success("No editing indicators were found.")

                st.markdown(
                    """
                    <div class="report-note">
                        <b>Important Note:</b>
                        Metadata and structural indicators provide
                        clues about a document's history. They do not
                        independently prove that a document has been
                        edited or manipulated.
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                # ---------------- DOWNLOAD REPORT ----------------

                report_text = f"""
NLC DOCUMENT ANALYZER
=====================

File Name: {result["file_name"]}
File Type: {result["file_type"]}

DOCUMENT INFORMATION
--------------------
"""

                if isinstance(details, dict):
                    for key, value in details.items():
                        report_text += f"{format_label(key)}: {format_value(value)}\n"

                report_text += "\nEDITING INDICATORS\n------------------\n"

                if signs:
                    for sign in signs:
                        report_text += f"- {sign}\n"

                else:
                    report_text += "No editing indicators were found.\n"

                report_text += """
NOTE:
Metadata and structural indicators are clues, not proof
that a document has been edited or manipulated.
"""

                st.divider()

                st.download_button(
                    label="DOWNLOAD ANALYSIS REPORT",
                    data=report_text,
                    file_name="NLC_document_analysis_report.txt",
                    mime="text/plain",
                    use_container_width=True,
                )

        except Exception as e:
            st.error(f"Analysis failed: {e}")

        finally:
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)


# ---------------- FOOTER ----------------

st.divider()

st.markdown(
    """
    <div class="footer">
        NLC Document Analyzer | AI Image Detection &
        Document Metadata Inspection
    </div>
    """,
    unsafe_allow_html=True,
)
