import importlib
import json
import os
import sys
from pathlib import Path

import streamlit as st


ROOT = Path(__file__).resolve().parent
SAVED_CONTEXTS = ROOT / "results" / "retrieval" / "size_1000_overlap_100" / "llm_contexts.json"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from retrieval import BM25Index


st.set_page_config(
    page_title="SLAI - ISG Mevzuat Asistani",
    page_icon=":shield:",
    layout="wide",
    initial_sidebar_state="expanded",
)


def load_saved_contexts():
    if not SAVED_CONTEXTS.exists():
        return []
    with SAVED_CONTEXTS.open("r", encoding="utf-8") as file:
        return json.load(file)


def build_demo_index(records):
    passages = {}
    for record in records:
        for method in ("hybrid", "bm25", "dense"):
            for context in record.get("methods", {}).get(method, []):
                passage_id = context.get("passage_id")
                if passage_id:
                    passages[passage_id] = {
                        "passage_id": passage_id,
                        "title": context.get("title", ""),
                        "section_marker": context.get("section_marker", ""),
                        "chapter_title": context.get("chapter_title", ""),
                        "text": context.get("text", ""),
                    }
    return BM25Index({key: value["text"] for key, value in passages.items()}), passages


def find_saved_question(question, records):
    normalized = " ".join(question.strip().lower().split())
    for record in records:
        saved = " ".join(record["question"].strip().lower().split())
        if normalized == saved:
            return record
    return None


@st.cache_resource
def load_demo_retrieval():
    records = load_saved_contexts()
    index, passages = build_demo_index(records)
    return records, index, passages


def load_live_retriever():
    chunks_dir = ROOT / "data" / "chunks" / "size_1000_overlap_100"
    qdrant_dir = ROOT / "data" / "qdrant"
    if not chunks_dir.exists() or not qdrant_dir.exists():
        return None

    try:
        return _build_live_retriever()
    except Exception:
        return None


@st.cache_resource
def _build_live_retriever():
    from retrieval.hybrid import HybridRetriever

    return HybridRetriever.from_experiment(
        experiment_name="size_1000_overlap_100",
        base_dir=ROOT,
    )


def load_generator():
    module_name = os.getenv("SLAI_GENERATOR_MODULE")
    function_name = os.getenv("SLAI_GENERATOR_FUNCTION", "generate_answer")
    if not module_name:
        return None
    try:
        module = importlib.import_module(module_name)
        function = getattr(module, function_name)
        if callable(function):
            return function
    except Exception:
        return None
    return None


def live_search(retriever, question, top_k=5, method="hybrid"):
    search = {
        "bm25": retriever.search_bm25,
        "dense": retriever.search_dense,
        "hybrid": retriever.search_hybrid,
    }[method]
    results = search(question, top_k=top_k)
    contexts = []
    for rank, result in enumerate(results, start=1):
        passage = retriever.get_passage_data(result.passage_id) or {}
        contexts.append({
            "rank": rank,
            "passage_id": result.passage_id,
            "score": float(result.score),
            "title": passage.get("title", ""),
            "section_marker": passage.get("section_marker") or "",
            "chapter_title": passage.get("chapter_title") or "",
            "text": passage.get("text", ""),
        })
    return contexts


def demo_search(records, index, passages, question, top_k=5, method="bm25"):
    exact = find_saved_question(question, records)
    if exact:
        contexts = exact["methods"].get(method, [])
        if contexts:
            return contexts[:top_k]

    results = index.search(question, top_k=top_k)
    contexts = []
    for rank, result in enumerate(results, start=1):
        passage = passages[result.passage_id]
        contexts.append({
            "rank": rank,
            "passage_id": result.passage_id,
            "score": float(result.score),
            "title": passage["title"],
            "section_marker": passage["section_marker"],
            "chapter_title": passage["chapter_title"],
            "text": passage["text"],
        })
    return contexts


def format_demo_answer(contexts):
    if not contexts:
        return (
            "Bu demo verisinde sorunuzla ilgili yeterli bir mevzuat pasajı bulunamadı.\n\n"
            "Canlı veri tabanı ve üretim modelinin bağlanması gerekir."
        )

    top = contexts[0]
    marker = top.get("section_marker") or "Mevzuat pasajı"
    title = top.get("title") or "Kaynak"
    text = top.get("text", "").strip()

    return (
        f"**En ilgili kaynak: {title}**\n\n"
        f"**{marker}**\n\n"
        f"{text}"
    )


def render_sources(contexts):
    if not contexts:
        st.caption("Kaynak pasaj bulunamadı.")
        return

    st.markdown("**Kaynaklar**")
    for context in contexts:
        marker = context.get("section_marker") or "Mevzuat pasajı"
        title = context.get("title") or "İSG mevzuatı"
        passage_id = context.get("passage_id", "")
        text = context.get("text", "")

        with st.expander(f"{marker} · {title}", expanded=False):
            st.write(text)
            st.code(passage_id, language=None)


def initialize_state():
    if "conversations" not in st.session_state:
        st.session_state.conversations = []
    if "active_conversation" not in st.session_state:
        st.session_state.active_conversation = None
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "chat_settings" not in st.session_state:
        st.session_state.chat_settings = {
            "method": "hybrid",
            "top_k": 5,
            "show_sources": True,
        }


METHOD_LABELS = {
    "bm25": "BM25",
    "dense": "Dense",
    "hybrid": "Hybrid (BM25 + Dense)",
}


@st.dialog("Ayarlar")
def show_settings_dialog(live_retriever):
    settings = st.session_state.chat_settings
    available_methods = (
        ["bm25", "dense", "hybrid"] if live_retriever else ["bm25"]
    )
    selected_method = (
        settings["method"]
        if settings["method"] in available_methods
        else available_methods[0]
    )

    with st.form("chat-settings-form"):
        method = st.selectbox(
            "Arama yöntemi",
            options=available_methods,
            index=available_methods.index(selected_method),
            format_func=lambda value: METHOD_LABELS[value],
        )
        top_k = st.slider(
            "Getirilecek kaynak sayısı",
            min_value=1,
            max_value=10,
            value=settings["top_k"],
        )
        show_sources = st.checkbox(
            "Kaynak pasajlarını göster",
            value=settings["show_sources"],
        )
        save = st.form_submit_button("Kaydet")

    if save:
        st.session_state.chat_settings = {
            "method": method,
            "top_k": top_k,
            "show_sources": show_sources,
        }
        st.rerun()
def new_chat():
    st.session_state.active_conversation = None
    st.session_state.messages = []


def load_conversation(index):
    conversation = st.session_state.conversations[index]
    st.session_state.active_conversation = index
    st.session_state.messages = conversation["messages"]


def save_conversation():
    if not st.session_state.messages:
        return
    title = "Yeni sohbet"
    for message in st.session_state.messages:
        if message["role"] == "user":
            title = message["content"][:36]
            break

    conversation = {
        "title": title,
        "messages": st.session_state.messages,
    }
    active = st.session_state.active_conversation
    if active is not None and 0 <= active < len(st.session_state.conversations):
        st.session_state.conversations[active] = conversation
    else:
        st.session_state.conversations.insert(0, conversation)
        st.session_state.active_conversation = 0


initialize_state()

st.markdown(
    """
    <style>
    :root {
        --slai-accent: #2dd4bf;
    }
    [data-testid="stHeader"] {
        background: transparent;
    }
    #MainMenu {
        display: none !important;
    }
    [data-testid="stAppDeployButton"] {
        display: none;
    }
    [data-testid="stToolbar"] {
        background: transparent;
    }
    [data-testid="stSidebar"] {
        background: #0f172a;
        border-right: 1px solid #1e293b;
    }
    [data-testid="stSidebarUserContent"] {
        padding-top: 0.75rem !important;
    }
    [data-testid="stSidebar"] * {
        color: #e5e7eb;
    }
    [data-testid="stSidebar"] [data-testid="stAlert"] {
        background: #1e293b !important;
        border: 1px solid #334155 !important;
    }
    [data-testid="stSidebar"] [data-testid="stAlert"] * {
        color: #e5e7eb !important;
    }
    [data-testid="stChatMessage"] {
        background: transparent;
        border: none;
        border-radius: 16px;
        margin-bottom: 10px;
    }
    [data-testid="stChatInput"] {
        border-radius: 18px;
        background: transparent;
    }
    [data-testid="stChatInput"] textarea {
        background: transparent !important;
        color: inherit !important;
        caret-color: #5eead4;
        border: none !important;
        box-shadow: none !important;
    }
    [data-testid="stChatInput"] textarea::placeholder {
        opacity: 0.65;
    }
    [data-testid="stChatInput"] button {
        color: inherit;
    }
    [data-testid="stBottom"] {
        background: transparent;
        border-top: 1px solid rgba(128, 128, 128, 0.2);
    }
    .st-key-settings_gear {
        display: flex;
        justify-content: flex-end;
        position: relative;
        z-index: 999999;
        transform: translateY(-7rem);
    }
    .st-key-settings_gear button {
        width: 2.5rem;
        min-height: 2.5rem;
        padding: 0;
        border: 0;
        border-radius: 0.75rem;
        background: transparent;
        font-size: 1.35rem;
    }
    .st-key-settings_gear button:hover {
        background: rgba(128, 128, 128, 0.16);
    }
    .stButton > button,
    .stButton > button[kind="secondary"] {
        border-radius: 10px;
    }
    .stExpander {
        border-radius: 10px;
    }
    .brand {
        display: flex;
        align-items: center;
        font-size: 22px;
        font-weight: 700;
        margin: 0 0 4px 0;
    }
    .brand-subtitle {
        color: #94a3b8;
        font-size: 12px;
        margin-bottom: 20px;
    }
    .hero {
        max-width: 760px;
        margin: 8vh auto 24px auto;
        text-align: center;
    }
    .hero h1 {
        font-size: clamp(34px, 5vw, 52px);
        line-height: 1.08;
        margin-bottom: 12px;
    }
    .hero p {
        font-size: 18px;
    }
    .sample-card {
        border-radius: 14px;
        padding: 14px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

live_retriever = load_live_retriever()
_, gear_column = st.columns([0.92, 0.08])
with gear_column:
    if st.button("⚙️", key="settings_gear", help="Ayarlar"):
        show_settings_dialog(live_retriever)

with st.sidebar:
    st.markdown(
        '<div class="brand">SLAI</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="brand-subtitle">OHS LLM Chatbot</div>',
        unsafe_allow_html=True,
    )

    if st.button("+ Yeni sohbet", use_container_width=True):
        new_chat()
        st.rerun()

    st.markdown("### Sohbetler")
    if not st.session_state.conversations:
        st.caption("Henüz kayıtlı sohbet yok")
    else:
        for index, conversation in enumerate(st.session_state.conversations):
            if st.button(
                conversation["title"],
                key=f"conversation-{index}",
                use_container_width=True,
            ):
                load_conversation(index)
                st.rerun()

    st.divider()

if not st.session_state.messages:
    st.markdown(
        """
        <div class="hero">
            <h1>İş sağlığı ve güvenliği mevzuatına sorun</h1>
            <p>Mevzuat maddelerini, kapsamı ve yükümlülükleri doğal dilde araştırın.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    sample_prompts = [
        "6331 sayılı Kanun kapsamında kimler vardır?",
        "İşverenin iş sağlığı ve güvenliği yükümlülükleri nelerdir?",
        "İşyeri hekimi ve iş güvenliği uzmanı görevlendirileceği işyerleri hangileridir?",
    ]
    columns = st.columns(3)
    for column, prompt in zip(columns, sample_prompts):
        with column:
            if st.button(prompt, use_container_width=True):
                st.session_state.pending_prompt = prompt


for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if (
            message["role"] == "assistant"
            and message.get("contexts")
            and st.session_state.chat_settings["show_sources"]
        ):
            render_sources(message["contexts"])


prompt = st.session_state.pop("pending_prompt", None)
if prompt is None:
    prompt = st.chat_input("Mevzuat hakkında bir soru sorun...")

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    records, demo_index, passages = load_demo_retrieval()
    generator = load_generator()
    settings = st.session_state.chat_settings
    active_method = settings["method"] if live_retriever else "bm25"

    with st.chat_message("assistant"):
        with st.spinner("Mevzuat pasajları aranıyor..."):
            if live_retriever:
                contexts = live_search(
                    live_retriever,
                    prompt,
                    top_k=settings["top_k"],
                    method=active_method,
                )
            else:
                contexts = demo_search(
                    records,
                    demo_index,
                    passages,
                    prompt,
                    top_k=settings["top_k"],
                    method=active_method,
                )

            if generator:
                try:
                    generated = generator(prompt, contexts)
                    if isinstance(generated, dict):
                        answer = str(generated.get("answer", "")).strip()
                        if not answer:
                            answer = format_demo_answer(contexts)
                        extra_citations = generated.get("citations", [])
                        if extra_citations:
                            contexts = contexts + [
                                {"passage_id": str(citation), "text": "", "title": "Model atıfı", "section_marker": "Atıf"}
                                for citation in extra_citations
                                if isinstance(citation, str)
                            ]
                    else:
                        answer = str(generated).strip()
                except Exception as error:
                    answer = (
                        "LLM üretimi çalıştırılırken bir hata oluştu.\n\n"
                        f"`{type(error).__name__}: {error}`"
                    )
            else:
                answer = format_demo_answer(contexts)

        st.markdown(answer)
        if settings["show_sources"]:
            render_sources(contexts)

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "contexts": contexts,
    })
    save_conversation()
