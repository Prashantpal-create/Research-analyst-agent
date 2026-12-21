import re
import time
import uuid

import streamlit as st

from agents import build_reader_agent, build_search_agent, writer_chain, critic_chain

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ResearchMind",
    page_icon="🔬",
    layout="centered",
    initial_sidebar_state="expanded",
)

# ── Styling ──────────────────────────────────────────────────────────────────
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600&family=Lora:wght@500;600&display=swap');

:root {
    --bg: #212121;
    --bg-side: #171717;
    --surface: #2b2b2b;
    --surface-2: #343434;
    --border: rgba(255,255,255,0.08);
    --text: #ececec;
    --muted: #9b9b9b;
    --accent: #ff8c32;
    --good: #50c878;
}

html, body, [class*="css"] { font-family: 'Inter', sans-serif; color: var(--text); }
.stApp { background: var(--bg); }

/* chrome */
#MainMenu, footer { visibility: hidden; }
header[data-testid="stHeader"] { background: transparent; }
.block-container { max-width: 780px; padding-top: 2rem; padding-bottom: 7rem; }

/* ── Sidebar ── */
section[data-testid="stSidebar"] { background: var(--bg-side); border-right: 1px solid var(--border); }
section[data-testid="stSidebar"] .block-container { padding-top: 1.2rem; }
.brand { display:flex; align-items:center; gap:.6rem; font-family:'Lora',serif; font-size:1.25rem; font-weight:600; margin-bottom:1.2rem; }
.brand .dot { width:30px; height:30px; border-radius:9px; display:grid; place-items:center;
    background: linear-gradient(135deg,#ff8c32,#ff5a1a); font-size:1rem; }
.side-label { font-size:.7rem; letter-spacing:.12em; text-transform:uppercase; color:var(--muted); margin:1.4rem 0 .4rem .3rem; }

section[data-testid="stSidebar"] .stButton > button {
    width:100%; justify-content:flex-start; text-align:left;
    background: transparent; border:none; color: var(--text);
    border-radius:10px; padding:.55rem .8rem; font-size:.88rem; font-weight:400;
    white-space:nowrap; overflow:hidden; text-overflow:ellipsis;
}
section[data-testid="stSidebar"] .stButton > button:hover { background: var(--surface); }
section[data-testid="stSidebar"] .stButton > button[kind="primary"] { background: var(--surface-2); }
section[data-testid="stSidebar"] .stButton:first-of-type > button {
    border:1px solid var(--border); font-weight:500;
}

/* ── Welcome ── */
.welcome { text-align:center; padding: 4.5rem 0 2rem; }
.welcome .orb { width:56px; height:56px; margin:0 auto 1.4rem; border-radius:18px; display:grid; place-items:center;
    font-size:1.7rem; background: linear-gradient(135deg,#ff8c32,#ff5a1a); box-shadow: 0 10px 40px rgba(255,140,50,.35); }
.welcome h1 { font-family:'Lora',serif; font-weight:500; font-size:2.3rem; margin:0 0 .5rem; letter-spacing:-.01em; }
.welcome p { color:var(--muted); font-size:1rem; margin:0; }

/* suggestion cards (main-area buttons) */
section.main .stButton > button, div[data-testid="stMain"] .stButton > button {
    background: var(--surface); border:1px solid var(--border); color: var(--text);
    border-radius:14px; padding:1rem 1.1rem; min-height:84px; width:100%;
    text-align:left; font-size:.88rem; font-weight:400; line-height:1.4;
    transition: background .15s, border-color .15s, transform .15s;
}
section.main .stButton > button:hover, div[data-testid="stMain"] .stButton > button:hover {
    background: var(--surface-2); border-color: rgba(255,140,50,.5); transform: translateY(-2px); color: var(--text);
}

/* ── Chat messages ── */
div[data-testid="stChatMessage"] { background: transparent; padding: .9rem 0; gap:.9rem; }
div[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    background: var(--surface); border-radius:18px; padding: .9rem 1.2rem; margin-left:auto; width:fit-content; max-width:85%;
}
div[data-testid="stChatMessage"] p { line-height:1.75; font-size:.96rem; }
div[data-testid="stChatMessage"] h1, div[data-testid="stChatMessage"] h2, div[data-testid="stChatMessage"] h3 {
    font-family:'Lora',serif; font-weight:600; margin-top:1.4rem;
}
div[data-testid="stChatMessage"] a { color: var(--accent); }

/* status box (agent steps) */
div[data-testid="stStatus"], details[data-testid="stExpander"] {
    background: var(--surface); border:1px solid var(--border); border-radius:12px;
}

/* score pill */
.score { display:inline-flex; align-items:center; gap:.4rem; padding:.25rem .75rem; border-radius:999px;
    font-size:.78rem; font-weight:600; background:rgba(80,200,120,.12); color:var(--good); border:1px solid rgba(80,200,120,.3); margin-bottom:.6rem; }
.score.mid { background:rgba(255,140,50,.12); color:var(--accent); border-color:rgba(255,140,50,.3); }
.score.low { background:rgba(255,90,90,.12); color:#ff6b6b; border-color:rgba(255,90,90,.3); }

/* download button */
.stDownloadButton > button { background:transparent; border:1px solid var(--border); color:var(--muted); border-radius:10px; font-size:.82rem; }
.stDownloadButton > button:hover { color:var(--text); border-color:var(--accent); }

/* ── Chat input ── */
div[data-testid="stChatInput"] { background: var(--surface); border:1px solid var(--border); border-radius:20px; }
div[data-testid="stChatInput"]:focus-within { border-color: rgba(255,140,50,.6); box-shadow:0 0 0 3px rgba(255,140,50,.1); }
div[data-testid="stChatInput"] textarea { color: var(--text); font-family:'Inter',sans-serif; }
div[data-testid="stBottom"] > div { background: linear-gradient(to top, var(--bg) 70%, transparent); }
</style>
""",
    unsafe_allow_html=True,
)

# ── State ────────────────────────────────────────────────────────────────────
DEFAULT_TITLE = "New research"


def new_chat():
    cid = uuid.uuid4().hex[:8]
    st.session_state.chats[cid] = {"title": DEFAULT_TITLE, "messages": []}
    st.session_state.current = cid


def open_chat(cid: str):
    st.session_state.current = cid


def set_pending(text: str):
    st.session_state.pending = text


if "chats" not in st.session_state:
    st.session_state.chats = {}
    st.session_state.pending = None
    new_chat()

chat = st.session_state.chats[st.session_state.current]

# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="brand"><div class="dot">🔬</div>ResearchMind</div>', unsafe_allow_html=True)
    st.button("＋  New research", on_click=new_chat, key="new_chat_btn")

    history = [(cid, c) for cid, c in st.session_state.chats.items() if c["messages"]]
    if history:
        st.markdown('<div class="side-label">Recent</div>', unsafe_allow_html=True)
        for cid, c in reversed(history):
            st.button(
                c["title"],
                key=f"chat_{cid}",
                on_click=open_chat,
                args=(cid,),
                type="primary" if cid == st.session_state.current else "secondary",
            )

    st.markdown('<div class="side-label">Pipeline</div>', unsafe_allow_html=True)
    st.markdown(
        """
<div style="font-size:.82rem;color:#9b9b9b;line-height:2;padding-left:.3rem;">
🔍 Search Agent<br>📄 Reader Agent<br>✍️ Writer Chain<br>🧐 Critic Chain
</div>""",
        unsafe_allow_html=True,
    )


# ── Rendering helpers ────────────────────────────────────────────────────────
def score_pill(critic_text: str) -> str:
    m = re.search(r"Score:\s*(\d+(?:\.\d+)?)\s*/\s*10", critic_text)
    if not m:
        return ""
    val = float(m.group(1))
    cls = "" if val >= 7 else ("mid" if val >= 5 else "low")
    return f'<span class="score {cls}">★ Critic score · {m.group(1)}/10</span>'


def render_assistant(msg: dict, idx: int):
    if msg.get("error"):
        st.error(msg["error"])
        return

    if msg.get("search") or msg.get("reader"):
        with st.expander("🔎  Research steps & sources", expanded=False):
            if msg.get("search"):
                st.markdown("**Search Agent**")
                st.markdown(msg["search"])
            if msg.get("reader"):
                st.markdown("**Reader Agent**")
                st.markdown(msg["reader"])

    st.markdown(msg["report"])set_pending

    st.download_button(
        "⬇  Download report (.md)",
        data=msg["report"],
        file_name=f"research_report_{idx}.md",
        mime="text/markdown",
        key=f"dl_{st.session_state.current}_{idx}",
    )

    if msg.get("critic"):
        with st.expander("🧐  Critic feedback", expanded=False):
            pill = score_pill(msg["critic"])
            if pill:
                st.markdown(pill, unsafe_allow_html=True)
            st.markdown(msg["critic"])


def run_pipeline(topic: str) -> dict:
    """Runs the 4-stage pipeline live inside the current assistant bubble."""
    out = {"role": "assistant"}
    try:
        status = st.status("Starting research…", expanded=True)

        with status:
            st.write("🔍 **Search Agent** — gathering recent information…")
            status.update(label="Searching the web…")
            sr = build_search_agent().invoke(
                {"messages": [("user", f"Find recent, reliable and detailed information about: {topic}")]}
            )
            out["search"] = sr["messages"][-1].content
            st.write("✅ Search complete")

            st.write("📄 **Reader Agent** — scraping top resources…")
            status.update(label="Reading sources…")
            rr = build_reader_agent().invoke(
                {
                    "messages": [
                        (
                            "user",
                            f"Based on the following search results about '{topic}', "
                            f"pick the most relevant URL and scrape it for deeper content.\n\n"
                            f"Search Results:\n{out['search'][:800]}",
                        )
                    ]
                }
            )
            out["reader"] = rr["messages"][-1].content
            st.write("✅ Content extracted")

        status.update(label="Research gathered", state="complete", expanded=False)

        research = f"SEARCH RESULTS:\n{out['search']}\n\nDETAILED SCRAPED CONTENT:\n{out['reader']}"
        payload = {"topic": topic, "research": research}

        # Stream the report token-by-token, like a chat reply
        try:
            out["report"] = st.write_stream(writer_chain.stream(payload))
        except Exception:
            out["report"] = writer_chain.invoke(payload)
            st.markdown(out["report"])

        with st.spinner("Critic is reviewing the report…"):
            out["critic"] = critic_chain.invoke({"report": out["report"]})

    except Exception as e:  # keep the chat usable if an API key / network call fails
        out = {"role": "assistant", "error": f"Something went wrong while researching:\n\n`{e}`"}
    return out


# ── Welcome screen ───────────────────────────────────────────────────────────
user_prompt = st.chat_input("Enter a research topic…")
if not user_prompt and st.session_state.pending:
    user_prompt = st.session_state.pending
    st.session_state.pending = None

if not chat["messages"] and not user_prompt:
    st.markdown(
        """
<div class="welcome">
    <div class="orb">🔬</div>
    <h1>What shall we research today?</h1>
    <p>Four AI agents search, read, write and critique — you get a finished report.</p>
</div>""",
        unsafe_allow_html=True,
    )
    suggestions = [
        ("🤖", "Latest breakthroughs in LLM agents"),
        ("🧬", "CRISPR gene editing: where are we now?"),
        ("⚛️", "Progress in nuclear fusion energy"),
    ]
    cols = st.columns(3)
    for col, (emoji, text) in zip(cols, suggestions):
        with col:
            st.button(f"{emoji}  {text}", key=f"sug_{text}", on_click=set_pending, args=(text,))

# ── Conversation ─────────────────────────────────────────────────────────────
for i, m in enumerate(chat["messages"]):
    if m["role"] == "user":
        with st.chat_message("user"):
            st.markdown(m["content"])
    else:
        with st.chat_message("assistant", avatar="🔬"):
            render_assistant(m, i)

if user_prompt:
    chat["messages"].append({"role": "user", "content": user_prompt})
    if chat["title"] == DEFAULT_TITLE:
        chat["title"] = user_prompt if len(user_prompt) <= 34 else user_prompt[:33] + "…"

    with st.chat_message("user"):
        st.markdown(user_prompt)

    with st.chat_message("assistant", avatar="🔬"):
        result = run_pipeline(user_prompt)

    chat["messages"].append(result)
    st.rerun()  # refresh so the sidebar history and saved message render cleanly