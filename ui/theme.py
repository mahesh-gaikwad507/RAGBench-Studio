"""Dribbble-inspired UI/UX (Wolfe Labs / DAOHub aesthetic): blue-violet-coral ambient backdrop, obsidian-indigo hero stage with topographic KPI tile & gradient area chart, and crisp white bento workbench."""
from __future__ import annotations

import html

import streamlit as st

_TOPO_SVG = (
    "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='240' height='240' viewBox='0 0 240 240'%3E"
    "%3Cg fill='none' stroke='%23FFFFFF' stroke-opacity='0.14' stroke-width='1'%3E"
    "%3Cpath d='M-20 40 Q 60 10 130 55 T 260 35'/%3E"
    "%3Cpath d='M-20 85 Q 70 45 140 95 T 260 75'/%3E"
    "%3Cpath d='M-20 130 Q 65 95 145 145 T 260 125'/%3E"
    "%3Cpath d='M-20 175 Q 75 145 150 190 T 260 170'/%3E"
    "%3Cpath d='M-20 215 Q 70 190 155 225 T 260 210'/%3E"
    "%3C/g%3E%3C/svg%3E"
)

_NAV_TECH_SVG = (
    "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='560' height='96' viewBox='0 0 560 96'%3E"
    "%3Cdefs%3E"
    "%3Cpattern id='tgrid' width='24' height='24' patternUnits='userSpaceOnUse'%3E"
    "%3Cpath d='M 24 0 L 0 0 0 24' fill='none' stroke='%23818CF8' stroke-opacity='0.12' stroke-width='0.75'/%3E"
    "%3C/pattern%3E"
    "%3C/defs%3E"
    "%3Crect width='560' height='96' fill='url(%23tgrid)'/%3E"
    "%3Cg stroke='%2360A5FA' stroke-opacity='0.28' stroke-width='1.2' fill='none'%3E"
    "%3Cpath d='M 24 48 L 88 48 L 116 26 L 198 26 L 234 48 L 312 48'/%3E"
    "%3Cpath d='M 88 48 L 118 72 L 204 72 L 234 48' stroke='%23F472B6' stroke-opacity='0.30' stroke-dasharray='4 3'/%3E"
    "%3Cpath d='M 312 48 L 368 24 L 444 24 L 492 48 L 542 48'/%3E"
    "%3Cpath d='M 312 48 L 372 74 L 452 74 L 492 48' stroke='%2367E8F9' stroke-opacity='0.25'/%3E"
    "%3C/g%3E"
    "%3Cg fill='%2367E8F9' fill-opacity='0.40'%3E"
    "%3Ccircle cx='24' cy='48' r='3'/%3E"
    "%3Ccircle cx='88' cy='48' r='3.5'/%3E"
    "%3Ccircle cx='116' cy='26' r='3'/%3E"
    "%3Ccircle cx='198' cy='26' r='3'/%3E"
    "%3Ccircle cx='234' cy='48' r='4'/%3E"
    "%3Ccircle cx='312' cy='48' r='3.5'/%3E"
    "%3Ccircle cx='492' cy='48' r='4'/%3E"
    "%3C/g%3E"
    "%3C/svg%3E"
)

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;600&display=swap');

:root {{
    --bg-outer: linear-gradient(125deg, #4B74FF 0%, #8C64F7 46%, #F55B8A 100%);
    --obsidian: #111218;
    --obsidian-card: #181922;
    --surface: rgba(255, 255, 255, 0.96);
    --surface-soft: #F8FAFC;
    --border: #E5E7EB;
    --ink: #111218;
    --ink-muted: #4B5563;
    --ink-subtle: #6B7280;
    --accent-cyan: #7CF3E8;
    --accent-indigo: #4F46E5;
    --accent-pink: #F43F5E;
}}

html, body, [class*="css"] {{
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
    color: var(--ink);
}}

#MainMenu, footer, header, [data-testid="stSidebar"], [data-testid="collapsedControl"] {{
    display: none !important;
}}

/* Outer Blue -> Violet -> Coral-Pink Gradient Backdrop like Dribbble Reference */
.stApp {{
    background-image: var(--bg-outer);
    background-attachment: fixed;
}}

.block-container {{
    padding-top: 1.5rem;
    padding-bottom: 3rem;
    max-width: 1220px;
    background: radial-gradient(circle at 24% 0%, rgba(124, 243, 232, 0.22), transparent 36%), #FFFFFF;
    border-radius: 26px;
    margin-top: 1rem;
    margin-bottom: 1.5rem;
    padding-left: 1.8rem !important;
    padding-right: 1.8rem !important;
    box-shadow: 0 32px 72px -24px rgba(15, 23, 42, 0.48);
}}

/* Dark Obsidian Hero Showcase Stage */
.hero-stage {{
    background:
        radial-gradient(circle at 82% 18%, rgba(244, 114, 182, 0.14), transparent 40%),
        radial-gradient(circle at 25% 15%, rgba(79, 70, 229, 0.22), transparent 44%),
        linear-gradient(165deg, #12131A 0%, #151621 65%, #191B28 100%);
    color: #FFFFFF;
    border-radius: 22px;
    padding: 1.75rem 1.9rem 1.55rem 1.9rem;
    margin-bottom: 1rem;
    border: 1px solid rgba(255, 255, 255, 0.08);
    box-shadow: 0 22px 48px -20px rgba(10, 11, 18, 0.65);
}}
.hero-top-grid {{
    display: grid;
    grid-template-columns: 1.25fr 0.72fr 1.25fr;
    gap: 1.15rem;
    align-items: stretch;
}}
@media (max-width: 960px) {{
    .hero-top-grid {{
        grid-template-columns: 1fr;
    }}
}}
.hero-copy {{
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    min-width: 0;
}}
.hero-eyebrow {{
    display: inline-flex;
    align-items: center;
    gap: 0.42rem;
    background: rgba(255, 255, 255, 0.07);
    border: 1px solid rgba(255, 255, 255, 0.14);
    border-radius: 999px;
    padding: 0.22rem 0.78rem;
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #C7D2FE;
    width: fit-content;
    margin-bottom: 0.65rem;
}}
.hero-copy h1 {{
    color: #FFFFFF;
    font-size: 2.05rem;
    font-weight: 700;
    letter-spacing: -0.03em;
    margin: 0 0 0.55rem 0;
    line-height: 1.12;
}}

/* Changing RAG Insights directly below RAGBench Studio title */
.hero-ticker {{
    background: rgba(255, 255, 255, 0.045);
    border: 1px solid rgba(255, 255, 255, 0.11);
    border-radius: 14px;
    padding: 0.58rem 0.85rem;
    margin-bottom: 0.75rem;
}}
.hero-ticker-head {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 0.25rem;
}}
.rag-ticker-tag {{
    display: inline-flex;
    align-items: center;
    gap: 0.36rem;
    color: #7CF3E8;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.65rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
}}
.rag-pulse {{
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: #7CF3E8;
    box-shadow: 0 0 8px #7CF3E8;
    animation: ragPulse 1.8s ease-in-out infinite;
}}
@keyframes ragPulse {{
    0%, 100% {{ opacity: 1; transform: scale(1); }}
    50% {{ opacity: 0.4; transform: scale(0.8); }}
}}
.rag-ticker-stage {{
    position: relative;
    min-height: 52px;
    display: flex;
    align-items: center;
}}
.rag-ticker-slide {{
    position: absolute;
    inset: 0;
    display: flex;
    flex-direction: column;
    justify-content: center;
    gap: 0.25rem;
    opacity: 0;
    transform: translateY(4px);
    animation: ragSlideCycle 32s linear infinite;
    pointer-events: none;
}}
.hero-ticker:hover .rag-ticker-slide {{
    animation-play-state: paused;
}}
.rag-ticker-top {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.45rem;
}}
.rag-ticker-pill {{
    display: inline-flex;
    align-items: center;
    padding: 0.12rem 0.56rem;
    border-radius: 999px;
    font-size: 0.70rem;
    font-weight: 800;
    color: #FFFFFF;
    white-space: nowrap;
}}
.rag-ticker-idx {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    font-weight: 700;
    color: #94A3B8;
}}
.rag-ticker-desc {{
    font-size: 0.79rem;
    color: rgba(226, 232, 240, 0.88);
    line-height: 1.35;
}}
@keyframes ragSlideCycle {{
    0% {{ opacity: 0; transform: translateY(4px); }}
    1.8% {{ opacity: 1; transform: translateY(0); pointer-events: auto; }}
    11.2% {{ opacity: 1; transform: translateY(0); pointer-events: auto; }}
    12.5% {{ opacity: 0; transform: translateY(-4px); pointer-events: none; }}
    100% {{ opacity: 0; transform: translateY(-4px); pointer-events: none; }}
}}

.hero-status-line {{
    display: inline-flex;
    align-items: center;
    gap: 0.5rem;
    border: 1px solid rgba(255, 255, 255, 0.18);
    border-radius: 999px;
    padding: 0.28rem 0.8rem;
    font-size: 0.74rem;
    color: #E2E8F0;
    width: fit-content;
}}
.status-dot {{
    width: 7px;
    height: 7px;
    border-radius: 50%;
    display: inline-block;
}}
.dot-on {{ background: #34D399; box-shadow: 0 0 8px #34D399; }}
.dot-off {{ background: #FBBF24; box-shadow: 0 0 8px #FBBF24; }}

/* Center Royal-Indigo Topographic Tile (matches reference "Current Token Price 50" card) */
.hero-topo-card {{
    background:
        url("{_TOPO_SVG}"),
        linear-gradient(155deg, #272B7A 0%, #1E215E 58%, #181A4B 100%);
    background-size: cover, auto;
    border: 1px solid rgba(165, 180, 252, 0.24);
    border-radius: 16px;
    padding: 1.05rem 1.05rem;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    box-shadow: 0 14px 28px -14px rgba(30, 33, 94, 0.75);
}}
.topo-title {{
    font-size: 0.78rem;
    font-weight: 700;
    color: #E0E7FF;
}}
.topo-big {{
    font-size: 2.55rem;
    font-weight: 700;
    line-height: 1;
    color: #FFFFFF;
    letter-spacing: -0.03em;
    margin: 0.35rem 0 0.2rem 0;
}}
.topo-sub {{
    font-size: 0.72rem;
    color: rgba(224, 231, 255, 0.78);
    line-height: 1.35;
    margin-bottom: 0.65rem;
}}
.topo-pill-cta {{
    background: #7CF3E8;
    color: #0F172A;
    font-size: 0.72rem;
    font-weight: 800;
    text-align: center;
    padding: 0.38rem 0.75rem;
    border-radius: 999px;
    letter-spacing: 0.01em;
}}

/* Right Visual Analytics Area Chart Card (matches reference "Visual analytics of DAO") */
.hero-chart-card {{
    background: rgba(255, 255, 255, 0.025);
    border: 1px solid rgba(255, 255, 255, 0.12);
    border-radius: 16px;
    padding: 0.9rem 1rem;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
}}
.chart-title {{
    font-size: 0.80rem;
    font-weight: 700;
    color: #F8FAFC;
}}
.chart-sub {{
    font-size: 0.70rem;
    color: #94A3B8;
    margin-bottom: 0.4rem;
}}

/* Bottom 3 Dark Feature Insight Cards inside Hero Stage */
.hero-bottom-cards {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 0.85rem;
    margin-top: 1.05rem;
}}
@media (max-width: 900px) {{
    .hero-bottom-cards {{
        grid-template-columns: 1fr;
    }}
}}
.hero-mini-card {{
    background: rgba(255, 255, 255, 0.035);
    border: 1px solid rgba(255, 255, 255, 0.09);
    border-radius: 14px;
    padding: 0.85rem 1rem;
}}
.hero-mini-card h4 {{
    margin: 0 0 0.28rem 0;
    font-size: 0.84rem;
    font-weight: 700;
    color: #F8FAFC;
}}
.hero-mini-card p {{
    margin: 0;
    font-size: 0.74rem;
    color: #94A3B8;
    line-height: 1.45;
}}

/* Navigation Switcher with RAG Technical Circuit/Vector Background */
.st-key-nav_tabs {{
    background:
        radial-gradient(circle at 84% 20%, rgba(244, 114, 182, 0.18), transparent 45%),
        radial-gradient(circle at 16% 80%, rgba(99, 102, 241, 0.24), transparent 45%),
        url("{_NAV_TECH_SVG}"),
        linear-gradient(125deg, #11121A 0%, #191C2E 52%, #221B35 100%) !important;
    background-size: auto, auto, cover, auto !important;
    border: 1px solid rgba(165, 180, 252, 0.24) !important;
    border-radius: 16px !important;
    padding: 0.58rem 0.85rem !important;
    box-shadow: 0 14px 30px -16px rgba(17, 18, 26, 0.6) !important;
}}
.st-key-nav_tabs button {{
    border-radius: 999px !important;
    padding: 0.48rem 1.05rem !important;
    font-weight: 700 !important;
    font-size: 0.84rem !important;
    white-space: nowrap !important;
    background: rgba(255, 255, 255, 0.08) !important;
    color: #E2E8F0 !important;
    border: 1px solid rgba(255, 255, 255, 0.18) !important;
    backdrop-filter: blur(6px);
}}
.st-key-nav_tabs button:hover {{
    background: rgba(124, 243, 232, 0.16) !important;
    border-color: rgba(124, 243, 232, 0.55) !important;
    color: #FFFFFF !important;
}}
.st-key-nav_tabs button[kind="primary"] {{
    background: linear-gradient(135deg, #5B6CF9 0%, #8B5CF6 60%, #EC4899 100%) !important;
    color: #FFFFFF !important;
    border: 1px solid rgba(255, 255, 255, 0.35) !important;
    box-shadow: 0 8px 22px -8px rgba(139, 92, 246, 0.8) !important;
}}
.nav-tech-badge {{
    display: flex;
    justify-content: flex-end;
    align-items: center;
    gap: 0.45rem;
    height: 100%;
    padding-top: 0.35rem;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.70rem;
    font-weight: 600;
    color: #A5B4FC;
    letter-spacing: 0.05em;
}}

/* Crisp White Bento Containers below Hero */
[data-testid="stVerticalBlockBorderWrapper"] {{
    background: var(--surface) !important;
    border: 1px solid #E5E7EB !important;
    border-radius: 18px !important;
    box-shadow: 0 10px 28px -18px rgba(15, 23, 42, 0.12) !important;
}}

/* Uploader polish */
[data-testid="stFileUploader"] section {{
    background: #F9FAFB;
    border: 1.5px dashed #CBD5E1;
    border-radius: 14px;
    padding: 0.75rem;
    transition: border-color 0.2s ease, background 0.2s ease;
}}
[data-testid="stFileUploader"] section:hover {{
    border-color: #4F46E5;
    background: #F5F3FF;
}}

/* Crisp Dark Obsidian Buttons (matches DAOHub "Get Involved" button) */
.stButton > button {{
    border-radius: 12px !important;
    font-weight: 600 !important;
    font-size: 0.85rem !important;
    transition: all 0.18s ease !important;
    border: 1px solid var(--border) !important;
}}
.stButton > button:hover {{
    transform: translateY(-1px);
    box-shadow: 0 8px 18px -8px rgba(17, 18, 24, 0.22);
}}
.stButton > button[kind="primary"] {{
    background: #111218 !important;
    color: #FFFFFF !important;
    border: none !important;
    box-shadow: 0 10px 22px -10px rgba(17, 18, 24, 0.55) !important;
}}
.stButton > button[kind="primary"]:hover {{
    background: #232534 !important;
}}

/* Curved-edge Rectangle Clickable RAG Method Boxes */
.st-key-rag_method_grid .stButton > button {{
    border-radius: 18px !important;
    min-height: 92px !important;
    padding: 0.8rem 0.95rem !important;
    text-align: left !important;
    justify-content: flex-start !important;
    align-items: flex-start !important;
    white-space: normal !important;
    line-height: 1.38 !important;
    transition: all 0.2s cubic-bezier(0.22, 1, 0.36, 1) !important;
}}
.st-key-rag_method_grid .stButton > button:hover {{
    transform: translateY(-2px);
}}
.st-key-rag_method_grid .stButton > button p {{
    margin: 0 !important;
    font-size: 0.85rem !important;
}}

/* Eye-psychology color palette: distinct calm pastel surfaces & high-contrast ink per RAG box */
.st-key-method_box_naive button {{
    background: linear-gradient(155deg, #ECFDF5 0%, #F7FEFB 100%) !important;
    border: 1.5px solid #6EE7B7 !important;
    color: #065F46 !important;
    box-shadow: 0 6px 16px -10px rgba(5, 150, 105, 0.26) !important;
}}
.st-key-method_box_naive button[kind="primary"] {{
    background: linear-gradient(135deg, #059669 0%, #047857 100%) !important;
    border-color: #065F46 !important;
    color: #FFFFFF !important;
}}

.st-key-method_box_advanced button {{
    background: linear-gradient(155deg, #EFF6FF 0%, #F8FBFF 100%) !important;
    border: 1.5px solid #93C5FD !important;
    color: #1E40AF !important;
    box-shadow: 0 6px 16px -10px rgba(37, 99, 235, 0.24) !important;
}}
.st-key-method_box_advanced button[kind="primary"] {{
    background: linear-gradient(135deg, #2563EB 0%, #1D4ED8 100%) !important;
    border-color: #1E40AF !important;
    color: #FFFFFF !important;
}}

.st-key-method_box_hybrid button {{
    background: linear-gradient(155deg, #F5F3FF 0%, #FAF8FF 100%) !important;
    border: 1.5px solid #C4B5FD !important;
    color: #5B21B6 !important;
    box-shadow: 0 6px 16px -10px rgba(124, 58, 237, 0.24) !important;
}}
.st-key-method_box_hybrid button[kind="primary"] {{
    background: linear-gradient(135deg, #7C3AED 0%, #6D28D9 100%) !important;
    border-color: #5B21B6 !important;
    color: #FFFFFF !important;
}}

.st-key-method_box_graph button {{
    background: linear-gradient(155deg, #FFFBEB 0%, #FFFEFA 100%) !important;
    border: 1.5px solid #FCD34D !important;
    color: #92400E !important;
    box-shadow: 0 6px 16px -10px rgba(217, 119, 6, 0.24) !important;
}}
.st-key-method_box_graph button[kind="primary"] {{
    background: linear-gradient(135deg, #D97706 0%, #B45309 100%) !important;
    border-color: #92400E !important;
    color: #FFFFFF !important;
}}

.st-key-method_box_corrective button {{
    background: linear-gradient(155deg, #F0FDF4 0%, #F8FFF9 100%) !important;
    border: 1.5px solid #86EFAC !important;
    color: #166534 !important;
    box-shadow: 0 6px 16px -10px rgba(22, 163, 74, 0.24) !important;
}}
.st-key-method_box_corrective button[kind="primary"] {{
    background: linear-gradient(135deg, #16A34A 0%, #15803D 100%) !important;
    border-color: #166534 !important;
    color: #FFFFFF !important;
}}

.st-key-method_box_self_rag button {{
    background: linear-gradient(155deg, #FFF1F2 0%, #FFF9FA 100%) !important;
    border: 1.5px solid #FDA4AF !important;
    color: #9F1239 !important;
    box-shadow: 0 6px 16px -10px rgba(225, 29, 72, 0.22) !important;
}}
.st-key-method_box_self_rag button[kind="primary"] {{
    background: linear-gradient(135deg, #E11D48 0%, #BE123C 100%) !important;
    border-color: #9F1239 !important;
    color: #FFFFFF !important;
}}

.st-key-method_box_adaptive button {{
    background: linear-gradient(155deg, #ECFEFF 0%, #F7FEFF 100%) !important;
    border: 1.5px solid #67E8F9 !important;
    color: #155E75 !important;
    box-shadow: 0 6px 16px -10px rgba(8, 145, 178, 0.24) !important;
}}
.st-key-method_box_adaptive button[kind="primary"] {{
    background: linear-gradient(135deg, #0891B2 0%, #0E7490 100%) !important;
    border-color: #155E75 !important;
    color: #FFFFFF !important;
}}

.st-key-method_box_agentic button {{
    background: linear-gradient(155deg, #EEF2FF 0%, #F8F9FF 100%) !important;
    border: 1.5px solid #A5B4FC !important;
    color: #3730A3 !important;
    box-shadow: 0 6px 16px -10px rgba(79, 70, 229, 0.24) !important;
}}
.st-key-method_box_agentic button[kind="primary"] {{
    background: linear-gradient(135deg, #4F46E5 0%, #4338CA 100%) !important;
    border-color: #3730A3 !important;
    color: #FFFFFF !important;
}}

/* Section Headers */
.sec-head {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 0.75rem;
    margin-bottom: 0.5rem;
    flex-wrap: wrap;
}}
.section-title {{
    font-size: 1.08rem;
    font-weight: 800;
    letter-spacing: -0.015em;
    color: var(--ink);
    margin: 0;
}}
.section-sub {{
    color: var(--ink-subtle);
    font-size: 0.84rem;
    margin: 0.12rem 0 0.7rem 0;
}}

/* Chips & Badges */
.chip {{
    display: inline-flex;
    align-items: center;
    gap: 0.28rem;
    padding: 0.18rem 0.62rem;
    border-radius: 999px;
    font-size: 0.74rem;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
    margin-left: 0.25rem;
}}
.chip.good {{ background: #DCFCE7; color: #166534; }}
.chip.mid {{ background: #FEF3C7; color: #92400E; }}
.chip.low {{ background: #FEE2E2; color: #991B1B; }}
.chip.na {{ background: #F1F5F9; color: #475569; }}
.chip.time {{ background: #FFF7ED; color: #9A3412; font-family: 'JetBrains Mono', monospace; }}
.chip.ret {{ background: #EEF2FF; color: #3730A3; font-family: 'JetBrains Mono', monospace; }}
.chip.active-pill {{ background: #CCFBF1; color: #0F766E; border: 1px solid #99F6E4; }}

/* Accuracy Banner & Bars */
.acc-banner {{
    background: var(--surface-soft);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 0.85rem 1.05rem;
    margin: 0.55rem 0 0.85rem 0;
}}
.acc-row {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 0.8rem;
    flex-wrap: wrap;
}}
.acc-score {{
    font-size: 1.5rem;
    font-weight: 800;
    font-family: 'JetBrains Mono', monospace;
    letter-spacing: -0.02em;
    color: var(--ink);
}}
.acc-bar-track {{
    width: 100%;
    height: 8px;
    background: #E2E8F0;
    border-radius: 999px;
    overflow: hidden;
    margin-top: 0.45rem;
}}
.acc-bar-fill {{
    height: 100%;
    border-radius: 999px;
}}

/* Insights Panel */
.insight-card {{
    background: var(--surface-soft);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 0.9rem 1rem;
    margin-bottom: 0.65rem;
}}
.insight-kicker {{
    font-size: 0.68rem;
    font-weight: 800;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #4F46E5;
    margin-bottom: 0.25rem;
}}
.insight-step {{
    display: flex;
    gap: 0.55rem;
    align-items: flex-start;
    margin-bottom: 0.4rem;
    font-size: 0.83rem;
    color: var(--ink-muted);
    line-height: 1.42;
}}
.insight-num {{
    flex-shrink: 0;
    width: 20px;
    height: 20px;
    border-radius: 50%;
    background: #EEF2FF;
    color: #4F46E5;
    font-size: 0.72rem;
    font-weight: 800;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    margin-top: 0.08rem;
}}

/* Document Row */
.doc-name {{
    font-weight: 700;
    font-size: 0.87rem;
    color: var(--ink);
    word-break: break-word;
}}
.doc-sub {{
    font-size: 0.75rem;
    color: var(--ink-subtle);
}}

/* Passage Card */
.passage-card {{
    background: var(--surface-soft);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 0.72rem 0.9rem;
    margin-bottom: 0.5rem;
}}
.passage-head {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 0.78rem;
    font-weight: 700;
    color: #4F46E5;
    margin-bottom: 0.28rem;
}}
.passage-body {{
    font-size: 0.82rem;
    color: var(--ink-muted);
    line-height: 1.48;
}}

/* Comparison Visual Matrix */
.cmp-bar-row {{
    display: grid;
    grid-template-columns: 1.15fr 1.4fr 1.4fr 0.75fr;
    align-items: center;
    gap: 0.85rem;
    padding: 0.65rem 0.9rem;
    border-radius: 14px;
    border: 1px solid var(--border);
    background: #FFFFFF;
    margin-bottom: 0.45rem;
}}
.cmp-label {{
    font-weight: 750;
    font-size: 0.88rem;
    color: var(--ink);
}}
.cmp-sub {{
    font-size: 0.74rem;
    color: var(--ink-subtle);
}}
.mini-track {{
    width: 100%;
    height: 7px;
    background: #E2E8F0;
    border-radius: 999px;
    overflow: hidden;
    margin-top: 0.25rem;
}}
.mini-fill {{
    height: 100%;
    border-radius: 999px;
}}

.hint {{
    background: #FFFBEB;
    border: 1px solid #FDE68A;
    border-left: 4px solid #D97706;
    padding: 0.62rem 0.92rem;
    border-radius: 10px;
    color: #78350F;
    font-size: 0.84rem;
}}
</style>
"""


def inject() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def _build_insights_slides(architectures: dict, method_insights: dict) -> str:
    slides = []
    total = len(architectures)
    for idx, (key, cls) in enumerate(architectures.items()):
        meta = method_insights.get(key, {})
        accent = meta.get("accent", "#4F46E5")
        badge = meta.get("badge", "RAG")
        delay = idx * 4
        slides.append(
            f'<div class="rag-ticker-slide" style="animation-delay:{delay}s;">'
            f'<div class="rag-ticker-top">'
            f'<span class="rag-ticker-pill" style="background:{html.escape(accent)};">'
            f'{html.escape(cls.name)} · {html.escape(badge)}</span>'
            f'<span class="rag-ticker-idx">{idx + 1}/{total}</span>'
            f'</div>'
            f'<div class="rag-ticker-desc">{html.escape(cls.description)}</div>'
            f'</div>'
        )
    return "".join(slides)


def _build_analytics_svg(results: list[dict] | None = None) -> str:
    """Smooth blue->violet->pink area chart SVG inspired by the Dribbble reference."""
    pts = [72, 68, 78, 84, 76, 88, 82, 92]
    if results:
        acc_vals = [(r.get("evaluation") or {}).get("accuracy_pct") for r in results]
        if any(isinstance(v, (int, float)) for v in acc_vals):
            pts = [max(18, min(98, int(v))) if isinstance(v, (int, float)) else 40 for v in acc_vals]
            while len(pts) < 8:
                pts.append(pts[-1])

    xs = [14 + i * 38 for i in range(8)]
    ys = [88 - round(v * 0.72) for v in pts[:8]]
    coords = list(zip(xs, ys))

    # Build smooth cubic curve path
    d = f"M {coords[0][0]} {coords[0][1]}"
    for i in range(1, len(coords)):
        x0, y0 = coords[i - 1]
        x1, y1 = coords[i]
        cx = (x0 + x1) / 2
        d += f" C {cx} {y0}, {cx} {y1}, {x1} {y1}"
    area_d = f"{d} L {coords[-1][0]} 92 L {coords[0][0]} 92 Z"
    peak_x, peak_y = max(coords, key=lambda c: -c[1])

    return (
        '<svg viewBox="0 0 296 100" width="100%" height="96" xmlns="http://www.w3.org/2000/svg">'
        '<defs>'
        '<linearGradient id="ragAreaGrad" x1="0%" y1="0%" x2="100%" y2="0%">'
        '<stop offset="0%" stop-color="#4F7BFF" stop-opacity="0.90"/>'
        '<stop offset="50%" stop-color="#A855F7" stop-opacity="0.88"/>'
        '<stop offset="100%" stop-color="#F43F5E" stop-opacity="0.92"/>'
        '</linearGradient>'
        '</defs>'
        '<g stroke="rgba(255,255,255,0.08)" stroke-width="1">'
        '<line x1="10" y1="22" x2="286" y2="22"/>'
        '<line x1="10" y1="45" x2="286" y2="45"/>'
        '<line x1="10" y1="68" x2="286" y2="68"/>'
        '<line x1="10" y1="92" x2="286" y2="92"/>'
        '</g>'
        f'<path d="{area_d}" fill="url(#ragAreaGrad)"/>'
        f'<path d="{d}" fill="none" stroke="#F8FAFC" stroke-opacity="0.55" stroke-width="1.5"/>'
        f'<circle cx="{peak_x}" cy="{max(14, peak_y - 8)}" r="4" fill="#F472B6"/>'
        '</svg>'
    )


def hero(
    *,
    ready_docs: int,
    total_chunks: int,
    engine_status: dict,
    model_name: str,
    provider: str = "ollama",
    architectures: dict | None = None,
    method_insights: dict | None = None,
    results: list[dict] | None = None,
) -> None:
    short_model = model_name.split("/")[-1].replace(":fastest", "")
    online = bool(engine_status.get("reachable") and engine_status.get("model_installed"))
    if provider in ("groq", "gemini", "huggingface"):
        online = bool(engine_status.get("reachable") and engine_status.get("token_set"))
    dot_cls = "dot-on" if online else "dot-off"
    status_txt = f"{short_model} · Ready" if online else f"{short_model} · Offline"

    slides_html = _build_insights_slides(architectures or {}, method_insights or {})
    ticker_html = (
        f'<div class="hero-ticker" title="Hover to pause · Auto-cycles through all {len(architectures or {})} RAG methods">'
        f'<div class="hero-ticker-head">'
        f'<span class="rag-ticker-tag"><span class="rag-pulse"></span>Live RAG Method Insights</span>'
        f'</div>'
        f'<div class="rag-ticker-stage">{slides_html}</div>'
        f'</div>'
        if architectures
        else ""
    )

    chart_svg = _build_analytics_svg(results)
    chart_label = "Live RAG Accuracy Curve" if results else "8-Method RAG Pipeline Profile"

    st.markdown(
        f'<div class="hero-stage">'
        f'<div class="hero-top-grid">'
        f'<div class="hero-copy">'
        f'<div>'
        f'<div class="hero-eyebrow">Retrieval-Augmented Generation · Workbench</div>'
        f'<h1>RAGBench Studio</h1>'
        f'{ticker_html}'
        f'</div>'
        f'<div class="hero-status-line"><span class="status-dot {dot_cls}"></span>'
        f'<span>{html.escape(status_txt)} · {ready_docs} PDF(s)</span></div>'
        f'</div>'
        f'<div class="hero-topo-card">'
        f'<div>'
        f'<div class="topo-title">Indexed Chunks</div>'
        f'<div class="topo-big">{total_chunks:,}</div>'
        f'<div class="topo-sub">Vector + BM25 chunks ready across {ready_docs} PDF(s)</div>'
        f'</div>'
        f'<div class="topo-pill-cta">{len(architectures or {})} RAG Engines Active</div>'
        f'</div>'
        f'<div class="hero-chart-card">'
        f'<div>'
        f'<div class="chart-title">Visual Analytics of RAG</div>'
        f'<div class="chart-sub">{html.escape(chart_label)}</div>'
        f'</div>'
        f'{chart_svg}'
        f'</div>'
        f'</div>'
        f'<div class="hero-bottom-cards">'
        f'<div class="hero-mini-card">'
        f'<h4>Fast Retrieval &amp; Fusion</h4>'
        f'<p>Combines dense BGE embeddings, Okapi BM25 keyword search, and Cross-Encoder reranking.</p>'
        f'</div>'
        f'<div class="hero-mini-card">'
        f'<h4>Self-Checking &amp; Graph</h4>'
        f'<p>Includes Corrective, Self-RAG verification, Adaptive routing, Agentic loops, and SQLite Graph RAG.</p>'
        f'</div>'
        f'<div class="hero-mini-card">'
        f'<h4>Real-Time Grounding &amp; Cache</h4>'
        f'<p>Calibrated accuracy scoring per method with persistent joblib PDF history for instant reload.</p>'
        f'</div>'
        f'</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def section(title: str, sub: str = "") -> None:
    sub_html = f'<div class="section-sub">{html.escape(sub)}</div>' if sub else ""
    st.markdown(f'<div class="section-title">{html.escape(title)}</div>{sub_html}', unsafe_allow_html=True)


def chip(text: str, kind: str, tip: str = "") -> str:
    return f'<span class="chip {kind}" title="{html.escape(tip, quote=True)}">{html.escape(text)}</span>'
