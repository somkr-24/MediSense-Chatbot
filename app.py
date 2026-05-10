"""
MediSense — Health Information Assistant
Streamlit frontend for the RAG chatbot.

Run with:
    streamlit run app.py

How Streamlit works:
    Every user interaction (button click, message sent) causes
    Streamlit to rerun this entire script from top to bottom.
    st.session_state is a dictionary that PERSISTS across reruns —
    this is how we keep chat history alive between messages.
"""

import os
import sys
import streamlit as st
from pathlib import Path

# ── Make sure Python can find our modules ──────────────────────────
# app.py is at project root: MediSense/app.py
# Our modules are at: MediSense/chatbot/rag.py etc.
# sys.path.insert(0, ...) tells Python where to look for imports.
BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from chatbot.rag import (
    load_groq_client,
    load_resources,
    answer_query
)

# ── PAGE CONFIG ────────────────────────────────────────────────────
# Must be the FIRST Streamlit call in the script.
# layout="wide" uses full browser width instead of narrow centered column.
st.set_page_config(
    page_title="MediSense",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── CUSTOM CSS ─────────────────────────────────────────────────────
# st.markdown with unsafe_allow_html=True lets us inject real CSS.
# We use this to make the UI look polished beyond Streamlit defaults.
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600&family=DM+Serif+Display&display=swap');

    /* Force light theme regardless of system preference */
    html, body, [class*="css"], [data-testid="stAppViewContainer"] {
        font-family: 'DM Sans', sans-serif;
        background-color: #f8f9fb !important;
        color: #1a1a1a !important;
    }

    /* Main content area */
    [data-testid="stMain"], .main, .block-container {
        background-color: #f8f9fb !important;
        color: #1a1a1a !important;
    }

    /* Force all text to be dark */
    p, span, div, h1, h2, h3, h4, li, label {
        color: #1a1a1a !important;
    }

    /* Hide default Streamlit header and footer */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}

    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #ffffff !important;
        border-right: 1px solid #e8ecf0;
    }

    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] span,
    [data-testid="stSidebar"] div,
    [data-testid="stSidebar"] label {
        color: #1a1a1a !important;
    }

    /* Chat input box */
    [data-testid="stChatInput"] {
        border-radius: 12px;
        border: 2px solid #2d6a4f !important;
        background-color: #ffffff !important;
        color: #1a1a1a !important;
    }

    /* Chat input text */
    [data-testid="stChatInput"] textarea {
        color: #1a1a1a !important;
        background-color: #ffffff !important;
    }

    /* User message bubbles */
    [data-testid="stChatMessage"] {
        background-color: #ffffff !important;
        border-radius: 12px !important;
        border: 1px solid #e8ecf0 !important;
        padding: 4px 8px !important;
        margin: 4px 0 !important;
        color: #1a1a1a !important;
    }

    /* All text inside chat messages */
    [data-testid="stChatMessage"] p,
    [data-testid="stChatMessage"] span,
    [data-testid="stChatMessage"] div {
        color: #1a1a1a !important;
    }

    /* Source card */
    .source-card {
        background: #f0f7f4 !important;
        border-left: 3px solid #2d6a4f;
        border-radius: 6px;
        padding: 8px 12px;
        margin: 4px 0;
        font-size: 0.85em;
        color: #333 !important;
    }

    .source-card a {
        color: #2d6a4f !important;
        text-decoration: none;
        font-weight: 500;
    }

    /* Disclaimer box */
    .disclaimer {
        background: #fff8e1 !important;
        border-left: 3px solid #f9a825;
        border-radius: 6px;
        padding: 8px 12px;
        font-size: 0.83em;
        color: #555 !important;
        margin-top: 8px;
    }

    /* Sidebar buttons */
    .stButton > button {
        border-radius: 20px !important;
        border: 1px solid #2d6a4f !important;
        color: #2d6a4f !important;
        background: white !important;
        font-size: 0.85em;
        padding: 2px 12px;
        margin: 2px 0;
        width: 100%;
        text-align: left;
        transition: all 0.2s;
    }

    .stButton > button:hover {
        background: #2d6a4f !important;
        color: white !important;
    }

    /* Title */
    .medisense-title {
        font-family: 'DM Serif Display', serif;
        font-size: 2em;
        color: #1a3c2e !important;
        margin: 0;
        padding: 0;
    }

    .medisense-sub {
        color: #6b8f71 !important;
        font-size: 0.9em;
        margin-top: -4px;
    }

    /* Divider */
    hr {
        border-color: #e8ecf0 !important;
    }

    /* Spinner text */
    [data-testid="stSpinner"] {
        color: #2d6a4f !important;
    }
    /* Chat input — cursor, placeholder, active state */
    [data-testid="stChatInputTextArea"],
    [data-testid="stChatInput"] textarea {
        color: #1a1a1a !important;
        background-color: #ffffff !important;
        caret-color: #2d6a4f !important;        /* blinking cursor color */
        border-radius: 12px !important;
    }

    /* Placeholder text */
    [data-testid="stChatInput"] textarea::placeholder {
        color: #888888 !important;
        opacity: 1 !important;
        font-style: italic;
    }

    /* Active/focused state — green border glow */
    [data-testid="stChatInput"]:focus-within {
        border: 2px solid #2d6a4f !important;
        box-shadow: 0 0 0 3px rgba(45, 106, 79, 0.15) !important;
        border-radius: 12px !important;
    }
</style>
""", unsafe_allow_html=True)


# ── CACHED RESOURCE LOADING ────────────────────────────────────────
# @st.cache_resource tells Streamlit: run this function ONCE,
# cache the result, and reuse it on every subsequent rerun.
#
# WITHOUT this: every time user sends a message, Streamlit reruns
# the script → reloads the 80MB embedding model → 10 second delay.
#
# WITH this: model loads once at startup, reused instantly forever.
# This is one of the most important Streamlit patterns to know.

@st.cache_resource
def load_all_resources():
    """
    Loads and caches:
      - Groq client (API connection)
      - SentenceTransformer embedding model (80MB, slow to load)
      - ChromaDB collection (803 vectors)

    Called once at app startup. Returns all three objects
    which are reused across all user interactions.
    """
    groq_client             = load_groq_client()
    embed_model, collection = load_resources()
    return groq_client, embed_model, collection


# ── SESSION STATE INITIALISATION ───────────────────────────────────
# st.session_state is a dictionary that survives Streamlit reruns.
# Think of it like a global variable that doesn't reset.
#
# We initialise keys here if they don't exist yet.
# 'if "key" not in st.session_state' prevents resetting on every rerun.

if "chat_history" not in st.session_state:
    # chat_history: list of {role, content} dicts
    # passed to answer_query() each time — gives the LLM memory
    st.session_state.chat_history = []

if "display_messages" not in st.session_state:
    # display_messages: what we show in the UI
    # includes citations and formatted text — separate from chat_history
    # because we don't want to pass citation noise to the LLM
    st.session_state.display_messages = []

if "last_sources" not in st.session_state:
    # last_sources: the retrieved chunks from the last query
    # shown in the sidebar as source cards
    st.session_state.last_sources = []


# ── LOAD RESOURCES ─────────────────────────────────────────────────
# This runs once (cached). Shows a spinner on first load.
with st.spinner("Loading MediSense... (first load takes ~15 seconds)"):
    try:
        groq_client, embed_model, collection = load_all_resources()
        resources_loaded = True
    except Exception as e:
        resources_loaded = False
        st.error(f"Failed to load resources: {e}")
        st.stop()  # st.stop() halts the script — like sys.exit() for Streamlit


# ── SIDEBAR ────────────────────────────────────────────────────────
# st.sidebar.anything() puts content in the left panel.
# Great for: settings, info, navigation, source display.

with st.sidebar:

    # Logo and title
    st.markdown('<p class="medisense-title">🩺 MediSense</p>', unsafe_allow_html=True)
    st.markdown('<p class="medisense-sub">Powered by Llama 3.3 · RAG · ChromaDB</p>', unsafe_allow_html=True)
    st.divider()

    # About section
    st.markdown("### About")
    st.markdown("""
    MediSense answers health questions using a curated knowledge base
    from **NHS**, **Healthline**, and **Mayo Clinic**.

    It uses **Retrieval-Augmented Generation (RAG)** — your question
    is matched against 800+ medical text chunks to find the most
    relevant information before generating an answer.
    """)

    st.divider()

    # Quick topic buttons
    # When clicked, these set a query in session_state
    # which triggers the chat on the next rerun
    st.markdown("### 💡 Try asking about")

    quick_topics = [
        "What is a fever and when is it dangerous?",
        "How do I treat food poisoning at home?",
        "What are signs of dehydration?",
        "Diet recommendations during pregnancy",
        "How to manage anxiety naturally?",
        "What causes back pain?",
        "How to treat acne?",
        "Tips for better sleep?",
    ]

    for topic in quick_topics:
        # Each button click sets session_state.quick_query
        # We check for this below and auto-submit it
        if st.button(topic, key=f"btn_{topic[:20]}"):
            st.session_state.quick_query = topic

    st.divider()

    # Sources used in last answer
    # This dynamically updates after each query
    if st.session_state.last_sources:
        st.markdown("### 📚 Sources Used")
        seen = set()
        for src in st.session_state.last_sources:
            if src["url"] not in seen:
                seen.add(src["url"])
                st.markdown(
                    f'<div class="source-card">'
                    f'<strong>{src["source_name"]}</strong> — {src["topic"]}<br>'
                    f'<a href="{src["url"]}" target="_blank">🔗 Read full article</a>'
                    f'</div>',
                    unsafe_allow_html=True
                )

    st.divider()

    # Clear chat button
    # Resets all session state and reruns from top
    if st.button("🗑️ Clear conversation", type="secondary"):
        st.session_state.chat_history     = []
        st.session_state.display_messages = []
        st.session_state.last_sources     = []
        st.rerun()  # forces immediate rerun to reflect cleared state

    # Stats
    st.markdown(
        f"<small style='color:#999'>Knowledge base: 803 chunks · "
        f"Topics: 10 · Sources: 3</small>",
        unsafe_allow_html=True
    )


# ── MAIN CHAT AREA ─────────────────────────────────────────────────

# Header
col1, col2 = st.columns([3, 1])
with col1:
    st.markdown('<h1 class="medisense-title">Health Information Assistant</h1>', unsafe_allow_html=True)
    st.markdown("Ask me anything about symptoms, conditions, diet, or wellness.")

st.divider()

# Welcome message — shown only when no messages yet
if not st.session_state.display_messages:
    st.markdown("""
    <div style="text-align:center; padding: 40px 20px; color: #888;">
        <div style="font-size: 3em;">🩺</div>
        <h3 style="color: #2d6a4f; font-family: 'DM Serif Display', serif;">
            How can I help you today?
        </h3>
        <p>Ask a health question below or pick a topic from the sidebar.</p>
        <p style="font-size:0.8em;">
            ⚠️ For informational purposes only. Always consult a qualified doctor.
        </p>
    </div>
    """, unsafe_allow_html=True)

# ── DISPLAY CHAT HISTORY ───────────────────────────────────────────
# st.chat_message("user") renders a user bubble
# st.chat_message("assistant") renders an assistant bubble
# Everything inside the 'with' block appears inside that bubble

for msg in st.session_state.display_messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])


# ── HANDLE INPUT ───────────────────────────────────────────────────
# Two sources of input:
#   1. st.chat_input() — user types in the box
#   2. st.session_state.quick_query — user clicked a sidebar button

# Check for sidebar button click
user_input = None
if "quick_query" in st.session_state and st.session_state.quick_query:
    user_input = st.session_state.quick_query
    st.session_state.quick_query = None  # clear so it doesn't re-trigger

# Check for typed input
# st.chat_input() returns the typed text when user hits Enter, else None
typed = st.chat_input("Ask me here...")
if typed:
    user_input = typed


# ── PROCESS AND RESPOND ────────────────────────────────────────────
if user_input and resources_loaded:

    # 1. Show user message immediately
    # We add to display_messages before calling the LLM
    # so the user sees their message right away
    st.session_state.display_messages.append({
        "role":    "user",
        "content": user_input
    })

    with st.chat_message("user"):
        st.markdown(user_input)

    # 2. Call RAG pipeline with spinner
    # st.spinner() shows a loading animation while the LLM is thinking
    with st.chat_message("assistant"):
        with st.spinner("Searching knowledge base..."):
            try:
                # answer_query returns:
                #   full_answer  — LLM text + citation text (for display)
                #   chat_history — updated with this turn (for LLM context)
                #
                # It also internally calls retrieve_chunks which we need
                # to access for the sidebar source cards.
                # So we call retrieve_chunks separately here too.
                from chatbot.rag import retrieve_chunks, build_prompt, build_citations

                # Get retrieved chunks (for sidebar display)
                retrieved = retrieve_chunks(user_input, embed_model, collection)
                st.session_state.last_sources = retrieved

                # Get full answer
                full_answer, st.session_state.chat_history = answer_query(
                    user_input,
                    embed_model,
                    collection,
                    groq_client,
                    st.session_state.chat_history
                )

                # Split answer from citation block for cleaner display
                # Citations are shown in sidebar, not inline
                answer_text = full_answer.split("\n\n📚 Sources:")[0]

                # Display the answer
                st.markdown(answer_text)

                # Disclaimer box
                st.markdown(
                    '<div class="disclaimer">'
                    '⚠️ <strong>Medical Disclaimer:</strong> \nThis information is for '
                    'educational purposes only and does not constitute medical advice. '
                    'Always consult a qualified healthcare professional.'
                    '</div>',
                    unsafe_allow_html=True
                )

                # Store display message (answer only, no citations)
                st.session_state.display_messages.append({
                    "role":    "assistant",
                    "content": answer_text
                })

            except Exception as e:
                error_msg = f"Sorry, something went wrong: {str(e)}"
                st.error(error_msg)
                st.session_state.display_messages.append({
                    "role":    "assistant",
                    "content": error_msg
                })

    # 3. Rerun to update sidebar sources
    # st.rerun() triggers a fresh top-to-bottom script run
    # which re-renders the sidebar with the new sources
    st.rerun()