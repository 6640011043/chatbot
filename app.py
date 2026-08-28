import streamlit as st
import streamlit.components.v1 as components
import datetime
from config import *
from pdf_loader import load_pdfs_from_directory
from rag_engine import (
    create_vector_db,
    create_gemini,
    ask_rag
)

# =============================================================
# Page Configuration & Layout
# =============================================================
st.set_page_config(
    page_title="ระบบ AI Chatbot กยศ. - มหาวิทยาลัยสงขลานครินทร์",
    layout="wide",
    initial_sidebar_state="expanded"
)

def load_css(file_name):
    with open(file_name, encoding="utf-8") as f:
        st.markdown(f'<style>{f.read()}</style>', unsafe_allow_html=True)

load_css("style.css")

# =============================================================
# Load System & FAISS Vector Store (Cached)
# =============================================================
@st.cache_resource
def load_system():
    documents = load_pdfs_from_directory(PDF_DIRECTORY)
    db = create_vector_db(documents)
    client = create_gemini(GEMINI_API_KEY)
    return db, client

db, client = load_system()

# =============================================================
# Sidebar Menu (#001a41 Deep Navy Blue Design)
# =============================================================

with st.sidebar:
    # ── New Chat Button ────────────────────────────────────────
    if st.button("แชทใหม่", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


    # ── Announcements Section ─────────────────────────────────
    st.markdown("""
        <div style="margin-top: 0.5 rem; padding: 0 0.25rem ;">
            <div style="font-size: 0.72rem; color: #94a3b8; font-weight: 600; display: flex; align-items: center; gap: 6px; margin-bottom: 0.6rem;">
                <svg fill="none" height="14" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round" stroke-width="2" viewBox="0 0 24 24" width="14" xmlns="http://www.w3.org/2000/svg"><path d="M6 8a6 6 0 0 1 12 0c0 7 3 9 3 9H3s3-2 3-9"></path><path d="M10.3 21a1.94 1.94 0 0 0 3.4 0"></path></svg>
                <span>ประกาศและข่าวสาร</span>
            </div>
            <div style="background: rgba(255, 255, 255, 0.05); border: 1px dashed rgba(255, 255, 255, 0.15); border-radius: 10px; padding: 1rem 0.5rem; text-align: center; margin-bottom: 200px;">
                <div style="font-size: 0.75rem; color: #94a3b8;">ยังไม่มีประกาศและข่าวสาร</div>
                <div style="font-size: 0.72rem; color: #60a5fa; margin-top: 6px; margin-bottom: 50px; cursor: pointer;">ดูประกาศทั้งหมด →</div>
            </div>
        </div>
    """, unsafe_allow_html=True)

    st.markdown("<div style='height: 1.5rem;'></div>", unsafe_allow_html=True)

    # ── Sidebar Action Buttons & User Card ────────────────────
    st.markdown("""
        <div style="display: flex; flex-direction: column; gap: 6px; padding: 0 0.25rem;">
            <div style="
                background: #003399; color: white; border-radius: 8px;
                padding: 0.5rem; display: flex; align-items: center; justify-content: center; gap: 8px; font-size: 0.8rem; font-weight: 500; cursor: pointer;
            "><svg fill="none" height="14" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round" stroke-width="2" viewBox="0 0 24 24" width="14" xmlns="http://www.w3.org/2000/svg"><path d="M19 21v-2a4 4 0 0 0-4-4H9a4 4 0 0 0-4 4v2"></path><circle cx="12" cy="7" r="4"></circle></svg> ดูข้อมูลส่วนตัว</div>
            <div style="
                background: #003399; color: white; border-radius: 8px;
                padding: 0.5rem; display: flex; align-items: center; justify-content: center; gap: 8px; font-size: 0.8rem; font-weight: 500; cursor: pointer;
            "><svg fill="none" height="14" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round" stroke-width="2" viewBox="0 0 24 24" width="14" xmlns="http://www.w3.org/2000/svg"><path d="M9 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h4"></path><polyline points="16 17 21 12 16 7"></polyline><line x1="21" x2="9" y1="12" y2="12"></line></svg> ออกจากระบบ</div>
        </div>
        <div style="
            margin-top: 1rem; background: rgba(255, 255, 255, 0.08); border: 1px solid rgba(255, 255, 255, 0.12);
            border-radius: 12px; padding: 0.65rem 0.85rem; display: flex; align-items: center; gap: 10px;
        ">
            <div style="
                width: 34px; height: 34px; border-radius: 50%; background: #003399;
                display: flex; align-items: center; justify-content: center; color: white; font-weight: 700; font-size: 0.8rem; flex-shrink: 0;
            ">กญ</div>
            <div style="flex: 1; min-width: 0;">
                <div style="font-weight: 600; font-size: 0.8rem; color: #ffffff; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;">กัญวรา ใจดี</div>
                <div style="font-size: 0.68rem; color: #94a3b8; margin-top: 1px;">รหัส: 6630214001</div>
            </div>
            <div style="display: flex; align-items: center; opacity: 0.6;"><svg fill="none" height="15" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round" stroke-width="2" viewBox="0 0 24 24" width="15" xmlns="http://www.w3.org/2000/svg"><circle cx="12" cy="12" r="3"></circle><path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 0 1 0 2.83 2 2 0 0 1-2.83 0l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-2 2 2 2 0 0 1-2-2v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 0 1-2.83 0 2 2 0 0 1 0-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1-2-2 2 2 0 0 1 2-2h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 0 1 0-2.83 2 2 0 0 1 2.83 0l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 0 1 2-2 2 2 0 0 1 2 2v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 0 1 2.83 0 2 2 0 0 1 0 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 0 1 2 2 2 2 0 0 1-2 2h-.09a1.65 1.65 0 0 0-1.51 1z"></path></svg></div>
        </div>
    """, unsafe_allow_html=True)

# Force view to start at the VERY TOP on initial load (overriding Streamlit auto-scroll to bottom)
if "messages" not in st.session_state or not st.session_state.messages:
    components.html("""
        <script>
            (function() {
                var pWin = window.parent;
                var pDoc = pWin.document;

                function forceScrollTop() {
                    try {
                        pWin.scrollTo(0, 0);
                        var selectors = ['.main', '[data-testid="stMain"]', '[data-testid="stMainBlockContainer"]', '.block-container'];
                        selectors.forEach(function(sel) {
                            var els = pDoc.querySelectorAll(sel);
                            els.forEach(function(el) {
                                el.scrollTop = 0;
                            });
                        });
                    } catch(e) {}
                }

                function hideWelcomeInstantly() {
                    try {
                        var selectors = [
                            '.welcome-section-wrapper',
                            '.welcome-hero-card',
                            '.quick-prompts-container'
                        ];
                        selectors.forEach(function(sel) {
                            var els = pDoc.querySelectorAll(sel);
                            els.forEach(function(el) {
                                el.style.setProperty('display', 'none', 'important');
                                el.style.setProperty('opacity', '0', 'important');
                                el.style.setProperty('visibility', 'hidden', 'important');
                            });
                        });
                        
                        // Hide Quick Prompt buttons row specifically
                        var mainButtons = pDoc.querySelectorAll('.main .stButton');
                        mainButtons.forEach(function(btn) {
                            var row = btn.closest('[data-testid="stHorizontalBlock"]');
                            if (row) {
                                row.style.setProperty('display', 'none', 'important');
                            }
                        });
                    } catch(e) {}
                }

                pDoc.addEventListener('click', function(e) {
                    var isSubmit = e.target.closest('button[data-testid="stChatInputSubmitButton"], .stButton button');
                    if (isSubmit) {
                        hideWelcomeInstantly();
                    }
                }, true);

                pDoc.addEventListener('keydown', function(e) {
                    if (e.key === 'Enter' && !e.shiftKey) {
                        var ta = e.target.closest('textarea[data-testid="stChatInputTextArea"]');
                        if (ta && ta.value.trim().length > 0) {
                            hideWelcomeInstantly();
                        }
                    }
                }, true);

                forceScrollTop();
                setTimeout(forceScrollTop, 30);
                setTimeout(forceScrollTop, 100);
                setTimeout(forceScrollTop, 300);
            })();
        </script>
    """, height=0)

# Render Top Header (KEEPS ORIGINAL LOGO SVG INTACT)
st.markdown("""
    <div class="top-header">
        <div style="display:flex; align-items:center; gap:16px;">
            <div class="header-logo-container">
                <svg viewBox="0 0 44 44" fill="none" xmlns="http://www.w3.org/2000/svg">
                    <rect width="44" height="44" rx="10" fill="#003366"/>
                    <text x="22" y="29" text-anchor="middle" fill="white" font-size="14" font-weight="800" font-family="Prompt, sans-serif" letter-spacing="-0.5">PSU</text>
                </svg>
            </div>
            <div>
                <div class="header-title">มหาวิทยาลัยสงขลานครินทร์</div>
                <div class="header-subtitle">วิทยาเขตสุราษฎร์ธานี</div>
            </div>
        </div>
    </div>
""", unsafe_allow_html=True)

# Main Content Sub Header Bar
st.markdown("""
    <div class="main-header-bar">
        <div class="main-header-info">
            <div class="main-header-icon"><svg fill="none" height="20" stroke="#003399" stroke-linecap="round" stroke-linejoin="round" stroke-width="2" viewBox="0 0 24 24" width="20" xmlns="http://www.w3.org/2000/svg"><path d="m4 6 8-4 8 4"></path><path d="m18 10 4 2v8a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2v-8l4-2"></path><path d="M14 22v-4a2 2 0 0 0-2-2v0a2 2 0 0 0-2 2v4"></path><polyline points="18 5 18 15 22 13"></polyline></svg></div>
            <div>
                <div class="main-header-title-group">
                    <span class="main-header-title">ระบบ AI Chatbot กยศ.</span>
                    <span class="main-header-tag">RAG System</span>
                </div>
                <div class="main-header-sub">มหาวิทยาลัยสงขลานครินทร์ วิทยาเขตสุราษฎร์ธานี</div>
            </div>
        </div>
        <div class="main-header-actions">
            <button class="tool-btn tool-btn-dark"><svg fill="none" height="14" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round" stroke-width="2" viewBox="0 0 24 24" width="14" xmlns="http://www.w3.org/2000/svg"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"></path><polyline points="7 10 12 15 17 10"></polyline><line x1="12" x2="12" y1="15" y2="3"></line></svg> ดาวน์โหลดแชท</button>
            <button class="tool-btn tool-btn-dark"><svg fill="none" height="14" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round" stroke-width="2" viewBox="0 0 24 24" width="14" xmlns="http://www.w3.org/2000/svg"><path d="M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8"></path><path d="M3 3v5h5"></path></svg> เริ่มใหม่</button>
            <button class="tool-btn tool-btn-primary"><svg fill="none" height="14" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round" stroke-width="2" viewBox="0 0 24 24" width="14" xmlns="http://www.w3.org/2000/svg"><path d="M19 21v-2a4 4 0 0 0-4-4H9a4 4 0 0 0-4 4v2"></path><circle cx="12" cy="7" r="4"></circle></svg> ส่วนเจ้าหน้าที่</button>
        </div>
    </div>
""", unsafe_allow_html=True)

# =============================================================
# Initialize Chat State & Handle Input / Pending Questions
# =============================================================
if "messages" not in st.session_state:
    st.session_state.messages = []

def handle_quick_prompt(q):
    st.session_state.messages.append({
        "role": "user", 
        "content": q, 
        "time": datetime.datetime.now().strftime("%H:%M")
    })

# Process chat input FIRST before checking if messages is empty
prompt_input = st.chat_input("พิมพ์คำถามเกี่ยวกับ กยศ. มหาวิทยาลัยสงขลานครินทร์...")
if prompt_input:
    st.session_state.messages.append({
        "role": "user", 
        "content": prompt_input, 
        "time": datetime.datetime.now().strftime("%H:%M")
    })


# Welcome Hero Card if no messages yet
welcome_placeholder = st.empty()

if not st.session_state.messages:
    with welcome_placeholder.container():
        st.markdown("""
            <div class="welcome-section-wrapper">
                <div class="welcome-hero-card" style="background: #ffffff; border: 1px solid #e2e8f0; border-radius: 14px; padding: 1.35rem 1.5rem; text-align: center; box-shadow: 0 2px 10px rgba(0,0,0,0.02); margin-bottom: 1rem;">
                    <div style="width: 44px; height: 44px; background: #e0e7ff; color: #003399; border-radius: 50%; display: flex; align-items: center; justify-content: center; margin: 0 auto 0.6rem auto;">
                        <svg fill="none" height="22" stroke="#003399" stroke-linecap="round" stroke-linejoin="round" stroke-width="2" viewBox="0 0 24 24" width="22" xmlns="http://www.w3.org/2000/svg"><path d="m4 6 8-4 8 4"></path><path d="m18 10 4 2v8a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2v-8l4-2"></path><path d="M14 22v-4a2 2 0 0 0-2-2v0a2 2 0 0 0-2 2v4"></path><polyline points="18 5 18 15 22 13"></polyline></svg>
                    </div>
                    <div style="color: #003399; font-weight: 700; margin-bottom: 0.35rem; font-size: 1.15rem;">ยินดีต้อนรับสู่ AI Chatbot กยศ.</div>
                    <p style="color: #64748b; font-size: 0.88rem; margin-bottom: 0; max-width: 600px; margin-left: auto; margin-right: auto; line-height: 1.55;">
                        สอบถามระเบียบ ขั้นตอน และหลักเกณฑ์การกู้ยืมเงิน กองทุนเงินให้กู้ยืมเพื่อการศึกษา มหาวิทยาลัยสงขลานครินทร์ วิทยาเขตสุราษฎร์ธานี ได้ทันทีครับ
                    </p>
                </div>
                <div class="quick-prompts-container">
                    <div class="quick-prompts-title">คำถามที่พบบ่อย (คลิกเพื่อสอบถาม):</div>
                </div>
            </div>
        """, unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        with col1:
            st.button("ขั้นตอนการยื่นกู้ยืมเงิน กยศ. รายใหม่", key="qp1", use_container_width=True, on_click=handle_quick_prompt, args=("ขั้นตอนการยื่นกู้ยืมเงิน กยศ. รายใหม่",))
            st.button("เอกสารที่ต้องใช้ประกอบการยื่นกู้", key="qp2", use_container_width=True, on_click=handle_quick_prompt, args=("เอกสารที่ต้องใช้ประกอบการยื่นกู้ กยศ. มีอะไรบ้าง",))
        with col2:
            st.button("กำหนดการและวันส่งเอกสาร กยศ.", key="qp3", use_container_width=True, on_click=handle_quick_prompt, args=("กำหนดการและวันส่งเอกสาร กยศ. ปีการศึกษานี้",))
            st.button("คุณสมบัติของผู้มีสิทธิ์กู้ยืม กยศ.", key="qp4", use_container_width=True, on_click=handle_quick_prompt, args=("คุณสมบัติของผู้มีสิทธิ์กู้ยืมเงิน กยศ. มีอะไรบ้าง",))

        st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)
    


# Render Chat History
for idx, message in enumerate(st.session_state.messages):

    # ==========================
    # Assistant Message
    # ==========================
    if message["role"] == "assistant":
        with st.chat_message("assistant"):
            # Main Answer Text
            st.markdown(message["content"])

            # Knowledge Sources / Citations
            if "retrieval" in message and message["retrieval"]:
                unique_files = []
                seen_files = set()
                for item in message["retrieval"]:
                    if item["filename"] not in seen_files:
                        seen_files.add(item["filename"])
                        unique_files.append(item["filename"])
                        
                with st.expander(
                    f"แหล่งข้อมูลอ้างอิงจากฐานความรู้ ({len(unique_files)} รายการ)"
                ):
                    citation_html = '<div class="citation-grid">'
                    for filename in unique_files:
                        citation_html += f'<div class="citation-mini-card"><span class="citation-mini-file"><svg fill="none" height="12" stroke="#64748b" stroke-linecap="round" stroke-linejoin="round" stroke-width="2" viewBox="0 0 24 24" width="12" xmlns="http://www.w3.org/2000/svg"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"></path><polyline points="14 2 14 8 20 8"></polyline></svg> {filename}</span></div>'
                    citation_html += '</div>'
                    st.markdown(citation_html, unsafe_allow_html=True)

            # AI Action Footer
            footer_html = f'<div class="ai-action-footer"><div class="ai-action-buttons"><button class="ai-action-btn"><svg fill="none" height="13" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round" stroke-width="2" viewBox="0 0 24 24" width="13" xmlns="http://www.w3.org/2000/svg"><rect height="14" rx="2" ry="2" width="14" x="8" y="8"></rect><path d="M4 16c-1.1 0-2-.9-2-2V4c0-1.1.9-2 2-2h10c1.1 0 2 .9 2 2"></path></svg> คัดลอก</button><button class="ai-action-btn"><svg fill="none" height="13" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round" stroke-width="2" viewBox="0 0 24 24" width="13" xmlns="http://www.w3.org/2000/svg"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"></path><polyline points="7 10 12 15 17 10"></polyline><line x1="12" x2="12" y1="15" y2="3"></line></svg> ดาวน์โหลด</button><span class="ai-action-divider"></span><button class="ai-action-btn ai-action-like"><svg fill="none" height="13" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round" stroke-width="2" viewBox="0 0 24 24" width="13" xmlns="http://www.w3.org/2000/svg"><path d="M7 10v12"></path><path d="M15 5.88 14 10h5.83a2 2 0 0 1 1.92 2.56l-2.33 8A2 2 0 0 1 17.5 22H4a2 2 0 0 1-2-2v-8a2 2 0 0 1 2-2h2.76a2 2 0 0 0 1.79-1.11L12 2h0a3.13 3.13 0 0 1 3 3.88Z"></path></svg></button><button class="ai-action-btn ai-action-dislike"><svg fill="none" height="13" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round" stroke-width="2" viewBox="0 0 24 24" width="13" xmlns="http://www.w3.org/2000/svg"><path d="M17 14V2"></path><path d="M9 18.12 10 14H4.17a2 2 0 0 1-1.92-2.56l2.33-8A2 2 0 0 1 6.5 2H20a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2h-2.76a2 2 0 0 0-1.79 1.11L12 22h0a3.13 3.13 0 0 1-3-3.88Z"></path></svg></button></div></div>'
            st.markdown(footer_html, unsafe_allow_html=True)

    # ==========================
    # User Message
    # ==========================
    else:
        with st.chat_message("user"):
            user_html = f'<div class="user-message-wrapper"><div class="user-bubble-container"><div class="user-chat-bubble"><div class="user-text">{message["content"]}</div></div><div class="user-time-outside">{message.get("time","")} น.</div></div><div class="user-avatar-icon"><svg fill="none" height="16" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round" stroke-width="2" viewBox="0 0 24 24" width="16" xmlns="http://www.w3.org/2000/svg"><path d="M19 21v-2a4 4 0 0 0-4-4H9a4 4 0 0 0-4 4v2"></path><circle cx="12" cy="7" r="4"></circle></svg></div></div>'
            st.markdown(user_html, unsafe_allow_html=True)

# =============================================================
# Process Assistant Response
# =============================================================

# If the last message is from the user, generate a response
if st.session_state.messages and st.session_state.messages[-1]["role"] == "user":
    last_question = st.session_state.messages[-1]["content"]
    
    # Render Assistant Typing Indicator
    with st.chat_message("assistant"):
        typing_html = '<div class="typing-indicator"><svg class="typing-spinner" fill="none" height="14" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round" stroke-width="2" viewBox="0 0 24 24" width="14" xmlns="http://www.w3.org/2000/svg"><path d="M11 4H4a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2v-7"></path><path d="M18.5 2.5a2.121 2.121 0 0 1 3 3L12 15l-4 1 1-4 9.5-9.5z"></path></svg> กำลังพิมพ์...</div>'
        st.markdown(typing_html, unsafe_allow_html=True)
        
        result = ask_rag(
            db=db,
            client=client,
            question=last_question,
            top_k=TOP_K
        )
        
    st.session_state.messages.append({
        "role": "assistant",
        "content": result["answer"],
        "retrieval": result["retrieval"],
        "time": datetime.datetime.now().strftime("%H:%M")
    })
    st.rerun()