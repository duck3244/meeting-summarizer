"""Streamlit web UI for Meeting Summarizer."""

import os
import time
import tempfile
from pathlib import Path

import streamlit as st
import plotly.express as px
import torch

from src.utils import load_config, format_timestamp
from src.preprocessor import AudioPreprocessor
from src.transcriber import Transcriber
from src.aligner import Aligner
from src.summarizer import Summarizer
from src.exporter import Exporter


st.set_page_config(
    page_title="Meeting Summarizer",
    page_icon="🎙️",  # noqa: RUF001
    layout="wide",
)


@st.cache_resource
def get_config():
    return load_config()


def init_session_state():
    """Initialize session state variables."""
    defaults = {
        "aligned_segments": None,
        "transcript_text": None,
        "summary": None,
        "speaker_names": {},
        "processing": False,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def render_sidebar():
    """Render the sidebar with controls."""
    st.sidebar.title("🎙️ Meeting Summarizer")

    uploaded_file = st.sidebar.file_uploader(
        "Upload audio/video file",
        type=["mp3", "wav", "flac", "ogg", "mp4", "webm", "m4a"],
    )

    language = st.sidebar.radio("Language", ["ko", "en"], index=0)

    enable_diarization = st.sidebar.checkbox(
        "Enable speaker diarization",
        value=False,
        help="Requires HuggingFace token and pyannote model access",
    )

    num_speakers = None
    if enable_diarization:
        speaker_option = st.sidebar.selectbox(
            "Number of speakers",
            ["Auto-detect", "2", "3", "4", "5", "6", "7", "8"],
        )
        num_speakers = None if speaker_option == "Auto-detect" else int(speaker_option)

    run_button = st.sidebar.button(
        "▶ Start Analysis", use_container_width=True, type="primary"
    )

    return uploaded_file, language, num_speakers, enable_diarization, run_button


def process_audio(
    uploaded_file, language, num_speakers, enable_diarization,
    progress_bar, status_text,
):
    """Run the full processing pipeline."""
    config = get_config()

    # Save uploaded file to temp
    with tempfile.NamedTemporaryFile(
        delete=False, suffix=Path(uploaded_file.name).suffix
    ) as tmp:
        tmp.write(uploaded_file.read())
        tmp_path = tmp.name

    try:
        # Step 1: Preprocess
        status_text.text("Step 1/5: Preprocessing audio...")
        progress_bar.progress(0.1)
        preprocessor = AudioPreprocessor(config)
        audio_path = preprocessor.process(tmp_path)

        # Step 2: ASR
        status_text.text("Step 2/5: Transcribing (faster-whisper)...")
        progress_bar.progress(0.25)
        transcriber = Transcriber(config)
        transcription = transcriber.transcribe(audio_path, language=language)
        transcriber.release()

        # Step 3: Diarization
        if enable_diarization:
            status_text.text("Step 3/5: Speaker diarization (pyannote)...")
            progress_bar.progress(0.50)
            from src.diarizer import Diarizer
            diarizer = Diarizer(config)
            diarization = diarizer.diarize(audio_path, num_speakers=num_speakers)
            diarizer.release()
        else:
            status_text.text("Step 3/5: Skipping diarization...")
            progress_bar.progress(0.50)
            diarization = [
                {"start": seg["start"], "end": seg["end"], "speaker": "SPEAKER_00"}
                for seg in transcription
            ]

        # Step 4: Alignment
        status_text.text("Step 4/5: Aligning transcript with speakers...")
        progress_bar.progress(0.70)
        aligner = Aligner()
        aligned = aligner.align(transcription, diarization)
        transcript_text = aligner.format_transcript(aligned)

        # Step 5: Summarization
        status_text.text("Step 5/5: Generating summary (LLM)...")
        progress_bar.progress(0.85)
        summarizer = Summarizer(config)
        summary = summarizer.summarize(transcript_text, language=language)
        summarizer.unload_model()

        progress_bar.progress(1.0)
        status_text.text("Done!")

        return aligned, transcript_text, summary

    finally:
        os.unlink(tmp_path)


def render_speaker_editor(aligned_segments):
    """Render speaker name editor."""
    speakers = sorted(set(seg["speaker"] for seg in aligned_segments))

    st.sidebar.markdown("---")
    st.sidebar.subheader("Speaker Names")

    speaker_names = {}
    for speaker in speakers:
        current = st.session_state["speaker_names"].get(speaker, "")
        new_name = st.sidebar.text_input(
            speaker, value=current, key=f"speaker_{speaker}"
        )
        if new_name:
            speaker_names[speaker] = new_name

    st.session_state["speaker_names"] = speaker_names
    return speaker_names


def render_transcript_tab(aligned_segments, speaker_names):
    """Render transcript tab with speaker colors."""
    COLORS = [
        "#FF6B6B", "#4ECDC4", "#45B7D1", "#96CEB4",
        "#FFEAA7", "#DDA0DD", "#98D8C8", "#F7DC6F",
    ]

    speakers = sorted(set(seg["speaker"] for seg in aligned_segments))
    speaker_color_map = {s: COLORS[i % len(COLORS)] for i, s in enumerate(speakers)}

    for seg in aligned_segments:
        ts = format_timestamp(seg["start"])
        speaker = seg["speaker"]
        display_name = speaker_names.get(speaker, speaker)
        color = speaker_color_map.get(speaker, "#FFFFFF")

        st.markdown(
            f'<span style="color: gray; font-size: 0.85em;">[{ts}]</span> '
            f'<span style="color: {color}; font-weight: bold;">{display_name}:</span> '
            f'{seg["text"]}',
            unsafe_allow_html=True,
        )


def render_summary_tab(summary):
    """Render summary tab."""
    st.markdown(summary)


def render_stats_tab(aligned_segments, speaker_names):
    """Render speaker statistics tab."""
    speaker_stats = {}
    for seg in aligned_segments:
        speaker = seg["speaker"]
        display_name = speaker_names.get(speaker, speaker)
        duration = seg["end"] - seg["start"]
        if display_name not in speaker_stats:
            speaker_stats[display_name] = {"duration": 0.0, "count": 0}
        speaker_stats[display_name]["duration"] += duration
        speaker_stats[display_name]["count"] += 1

    names = list(speaker_stats.keys())
    durations = [speaker_stats[n]["duration"] for n in names]
    counts = [speaker_stats[n]["count"] for n in names]

    col1, col2 = st.columns(2)

    with col1:
        fig = px.pie(
            values=durations, names=names,
            title="Speaking Time Distribution",
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = px.bar(
            x=names, y=counts,
            title="Number of Speaking Turns",
            labels={"x": "Speaker", "y": "Turns"},
        )
        st.plotly_chart(fig, use_container_width=True)


def render_downloads(aligned_segments, transcript_text, summary, speaker_names):
    """Render download buttons."""
    exporter = Exporter("output")

    st.subheader("Download Results")
    col1, col2, col3, col4 = st.columns(4)

    txt_path = exporter.export_txt(transcript_text, summary)
    with col1:
        with open(txt_path, "r", encoding="utf-8") as f:
            st.download_button("📄 TXT", f.read(), "meeting_result.txt")

    docx_path = exporter.export_docx(transcript_text, summary)
    with col2:
        with open(docx_path, "rb") as f:
            st.download_button("📝 DOCX", f.read(), "meeting_result.docx")

    srt_path = exporter.export_srt(aligned_segments, speaker_names)
    with col3:
        with open(srt_path, "r", encoding="utf-8") as f:
            st.download_button("🎬 SRT", f.read(), "meeting_result.srt")

    json_path = exporter.export_json(aligned_segments, summary, speaker_names)
    with col4:
        with open(json_path, "r", encoding="utf-8") as f:
            st.download_button("📊 JSON", f.read(), "meeting_result.json")


def main():
    init_session_state()
    uploaded_file, language, num_speakers, enable_diarization, run_button = render_sidebar()

    st.title("🎙️ Meeting Summarizer")
    st.caption("Automated meeting transcription with speaker diarization and LLM summarization")

    # Process audio
    if run_button and uploaded_file:
        progress_bar = st.progress(0)
        status_text = st.empty()

        with st.spinner("Processing..."):
            aligned, transcript_text, summary = process_audio(
                uploaded_file, language, num_speakers, enable_diarization,
                progress_bar, status_text,
            )
            st.session_state["aligned_segments"] = aligned
            st.session_state["transcript_text"] = transcript_text
            st.session_state["summary"] = summary
            st.session_state["speaker_names"] = {}

        st.success("Analysis complete!")

    elif run_button and not uploaded_file:
        st.warning("Please upload an audio/video file first.")

    # Display results
    if st.session_state["aligned_segments"] is not None:
        aligned = st.session_state["aligned_segments"]
        transcript_text = st.session_state["transcript_text"]
        summary = st.session_state["summary"]

        speaker_names = render_speaker_editor(aligned)

        tab1, tab2, tab3 = st.tabs(["📄 Transcript", "📝 Summary", "📊 Statistics"])

        with tab1:
            render_transcript_tab(aligned, speaker_names)

        with tab2:
            render_summary_tab(summary)

        with tab3:
            render_stats_tab(aligned, speaker_names)

        st.markdown("---")
        render_downloads(aligned, transcript_text, summary, speaker_names)

    else:
        st.info(
            "Upload an audio/video file and click 'Start Analysis' to begin. "
            "Supported formats: mp3, wav, flac, ogg, mp4, webm, m4a"
        )


if __name__ == "__main__":
    main()
