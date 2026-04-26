import os
import streamlit as st
from typing import TypedDict
from dotenv import load_dotenv

from langgraph.graph import StateGraph, END
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import SystemMessage, HumanMessage

# Load environment variables (API Key)
load_dotenv()

# ==========================================
# 1. DEFINE SHARED STATE (CONTEXT PASSING)
# ==========================================
class AgentState(TypedDict):
    """Shared state passed linearly between different agents in the LangGraph."""
    # User Context
    destination: str
    days: str
    budget: str
    user_requests: str
    
    # Internal agent contextual passing
    attraction_ideas: str
    cost_analysis: str
    draft_itinerary: str
    final_itinerary: str

# ==========================================
# 2. DEFINE AGENTS (NODES)
# ==========================================
# Instantiate Google Gemini model globally for our Langchain nodes
# NOTE: Using a lower temperature for logic nodes, higher for formatting
llm_logic = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite", temperature=0.2)
llm_creative = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite", temperature=0.7)

def destination_expert_node(state: AgentState):
    """Agent 1: Determines optimal attractions based on parameters."""
    print("--- 🕵️ [Agent 1/4] Destination Expert researching areas... ---")
    sys_msg = SystemMessage(content="You are a world-class travel destination researcher.")
    prompt = f"Suggest the top distinct attractions in {state['destination']} for a {state['days']} day trip. The user's interests: {state['user_requests']}."
    
    response = llm_logic.invoke([sys_msg, HumanMessage(content=prompt)])
    # Returning dict updates the 'AgentState' values
    return {"attraction_ideas": response.content}

def budget_analyst_node(state: AgentState):
    """Agent 2: Projects rigorous financial feasibility."""
    print("--- 💰 [Agent 2/4] Budget Analyst calculating finances... ---")
    sys_msg = SystemMessage(content="You are a strict travel finance analyst.")
    prompt = f"The user has a '{state['budget']}' budget for {state['destination']}. Based on these proposed activities:\n{state['attraction_ideas']}\nEstimate the realistic daily costs (Food, Transport, Activity allowances). Be completely transparent."
    
    response = llm_logic.invoke([sys_msg, HumanMessage(content=prompt)])
    return {"cost_analysis": response.content}

def logistics_manager_node(state: AgentState):
    """Agent 3: Sequences temporal flows mapped to geography/efficiency."""
    print("--- 🗺️ [Agent 3/4] Logistics Manager mapping sequences... ---")
    sys_msg = SystemMessage(content="You are a top-tier itinerary planner and logistics director.")
    prompt = f"Create a structured day-by-day itinerary for {state['days']} days avoiding zigzagging across the map. Use these inputs exactly:\nAttractions:\n{state['attraction_ideas']}\nFinancial Constraints:\n{state['cost_analysis']}"
    
    response = llm_logic.invoke([sys_msg, HumanMessage(content=prompt)])
    return {"draft_itinerary": response.content}

def travel_writer_node(state: AgentState):
    """Agent 4: Packages the data into a beautiful end-report."""
    print("--- ✍️ [Agent 4/4] Travel Writer finalising the document... ---")
    sys_msg = SystemMessage(content="You are an engaging and highly-awarded travel blogger. Output beautiful, engaging markdown.")
    prompt = f"Take this raw logistics itinerary and write an incredible, immersive travel guide for the user:\n{state['draft_itinerary']}\nEnsure the costs are highlighted clearly alongside engaging context!"
    
    response = llm_creative.invoke([sys_msg, HumanMessage(content=prompt)])
    return {"final_itinerary": response.content}

# ==========================================
# 3. BUILD LANGGRAPH
# ==========================================
def build_multi_agent_system():
    # Construct base StateGraph schema
    workflow = StateGraph(AgentState)
    
    # Define Nodes (The actual distinct Agents)
    workflow.add_node("expert", destination_expert_node)
    workflow.add_node("analyst", budget_analyst_node)
    workflow.add_node("logistics", logistics_manager_node)
    workflow.add_node("writer", travel_writer_node)
    
    # Define Edges (The Pipeline Execution Flow)
    workflow.set_entry_point("expert")
    workflow.add_edge("expert", "analyst")
    workflow.add_edge("analyst", "logistics")
    workflow.add_edge("logistics", "writer")
    workflow.add_edge("writer", END)
    
    return workflow.compile()

# ==========================================
# 4. STREAMLIT APP UI
# ==========================================
def main():
    st.set_page_config(page_title="LazyPlanner", page_icon="✈️", layout="wide", initial_sidebar_state="collapsed")

    st.markdown("""
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&family=Sora:wght@700;800&display=swap');

            .stApp {
                background: linear-gradient(160deg, #020c18 0%, #041a2e 55%, #010d1a 100%);
                color: #e0f2fe;
                font-family: 'Plus Jakarta Sans', sans-serif;
            }

            /* ── Hero ── */
            .hero-wrap {
                text-align: center;
                padding: 52px 0 36px;
            }
            .hero-badge {
                display: inline-block;
                background: rgba(6,182,212,0.10);
                border: 1px solid rgba(6,182,212,0.32);
                color: #22d3ee;
                padding: 6px 18px;
                border-radius: 999px;
                font-size: 0.75rem;
                font-weight: 700;
                letter-spacing: 2px;
                text-transform: uppercase;
                margin-bottom: 22px;
            }
            .hero-title {
                font-family: 'Sora', sans-serif;
                font-size: 4.2rem;
                font-weight: 800;
                color: #e0f2fe;
                line-height: 1.1;
                margin-bottom: 14px;
            }
            .hero-title span {
                background: linear-gradient(90deg, #06b6d4, #34d399);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
            }
            .hero-sub {
                font-size: 1.15rem;
                color: #4a7fa0;
                font-weight: 300;
                margin-bottom: 0;
            }

            /* ── Agent pipeline cards ── */
            .agent-card {
                background: rgba(6,182,212,0.05);
                border: 1px solid rgba(6,182,212,0.14);
                border-radius: 14px;
                padding: 22px 16px;
                text-align: center;
                position: relative;
                height: 100%;
            }
            .agent-num {
                position: absolute;
                top: -11px; left: -11px;
                width: 24px; height: 24px;
                border-radius: 50%;
                background: #06b6d4;
                color: #020c18;
                font-size: 0.7rem;
                font-weight: 800;
                display: flex;
                align-items: center;
                justify-content: center;
            }
            .agent-icon  { font-size: 2rem; margin-bottom: 10px; }
            .agent-name  { font-weight: 700; font-size: 0.85rem; color: #22d3ee; margin-bottom: 6px; letter-spacing: .3px; }
            .agent-desc  { font-size: 0.77rem; color: #2d6080; line-height: 1.45; }
            .pipe-arrow  { color: #0e4f6e; font-size: 1.4rem; display:flex; align-items:center; justify-content:center; height:100%; }

            /* ── Form ── */
            div[data-testid="stForm"] {
                background: rgba(255,255,255,0.02) !important;
                border: 1px solid rgba(6,182,212,0.16) !important;
                border-radius: 20px !important;
                padding: 40px !important;
                box-shadow: 0 0 80px rgba(6,182,212,0.04) !important;
            }
            .stTextInput>div>div>input {
                background-color: rgba(0,0,0,0.35) !important;
                color: #e0f2fe !important;
                border: 1px solid rgba(6,182,212,0.16) !important;
                border-radius: 10px !important;
                padding: 12px 16px !important;
                font-size: 0.97rem !important;
                font-family: 'Plus Jakarta Sans', sans-serif !important;
                transition: border-color .25s, box-shadow .25s;
            }
            .stTextInput>div>div>input:focus {
                border-color: #06b6d4 !important;
                box-shadow: 0 0 0 3px rgba(6,182,212,0.14) !important;
                background-color: rgba(0,0,0,0.5) !important;
            }
            .stTextInput>div>div>input::placeholder { color: #0e3d55 !important; }
            label {
                color: #38bdf8 !important;
                font-weight: 600 !important;
                font-size: 0.78rem !important;
                text-transform: uppercase;
                letter-spacing: .6px;
                font-family: 'Plus Jakarta Sans', sans-serif !important;
            }

            /* ── Submit button ── */
            div[data-testid="stFormSubmitButton"] > button {
                background: linear-gradient(90deg, #06b6d4 0%, #34d399 100%) !important;
                color: #020c18 !important;
                font-weight: 800 !important;
                font-size: 0.95rem !important;
                border: none !important;
                border-radius: 12px !important;
                padding: 14px 30px !important;
                width: 100% !important;
                margin-top: 12px !important;
                letter-spacing: 1.2px;
                text-transform: uppercase;
                transition: transform .25s, box-shadow .25s !important;
                box-shadow: 0 4px 22px rgba(6,182,212,0.28) !important;
            }
            div[data-testid="stFormSubmitButton"] > button:hover {
                transform: translateY(-2px) !important;
                box-shadow: 0 8px 32px rgba(6,182,212,0.48) !important;
            }

            /* ── Result heading ── */
            .result-title {
                font-family: 'Sora', sans-serif;
                font-size: 1.9rem;
                font-weight: 800;
                background: linear-gradient(90deg, #06b6d4, #34d399);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
                text-align: center;
                margin: 32px 0 24px;
            }

            #MainMenu {visibility: hidden;}
            footer     {visibility: hidden;}
            header     {visibility: hidden;}
        </style>
    """, unsafe_allow_html=True)

    # ── Hero ─────────────────────────────────────────────────────
    st.markdown("""
        <div class='hero-wrap'>
            <div class='hero-badge'>✈️ &nbsp;Powered by 4 Specialized AI Agents</div>
            <div class='hero-title'>Explore More.<br><span>Stress Less.</span></div>
            <p class='hero-sub'>Tell us where you're going — our agents handle the rest.</p>
        </div>
    """, unsafe_allow_html=True)

    # ── Agent pipeline ────────────────────────────────────────────
    c1, arr1, c2, arr2, c3, arr3, c4 = st.columns([4, 1, 4, 1, 4, 1, 4])
    with c1:
        st.markdown("""<div class='agent-card'><div class='agent-num'>1</div>
            <div class='agent-icon'>🕵️</div>
            <div class='agent-name'>Destination Expert</div>
            <div class='agent-desc'>Researches the best attractions based on your interests</div>
        </div>""", unsafe_allow_html=True)
    with arr1:
        st.markdown("<div class='pipe-arrow'>→</div>", unsafe_allow_html=True)
    with c2:
        st.markdown("""<div class='agent-card'><div class='agent-num'>2</div>
            <div class='agent-icon'>💰</div>
            <div class='agent-name'>Budget Analyst</div>
            <div class='agent-desc'>Estimates realistic daily costs for food, transport & activities</div>
        </div>""", unsafe_allow_html=True)
    with arr2:
        st.markdown("<div class='pipe-arrow'>→</div>", unsafe_allow_html=True)
    with c3:
        st.markdown("""<div class='agent-card'><div class='agent-num'>3</div>
            <div class='agent-icon'>🗺️</div>
            <div class='agent-name'>Logistics Manager</div>
            <div class='agent-desc'>Sequences attractions into efficient day-by-day routes</div>
        </div>""", unsafe_allow_html=True)
    with arr3:
        st.markdown("<div class='pipe-arrow'>→</div>", unsafe_allow_html=True)
    with c4:
        st.markdown("""<div class='agent-card'><div class='agent-num'>4</div>
            <div class='agent-icon'>✍️</div>
            <div class='agent-name'>Travel Writer</div>
            <div class='agent-desc'>Crafts an immersive, beautifully written final travel guide</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<div style='margin-top:44px'></div>", unsafe_allow_html=True)

    if not os.getenv("GOOGLE_API_KEY"):
        st.error("❌ GOOGLE_API_KEY is missing — check your .env file.")
        return

    # ── Form ──────────────────────────────────────────────────────
    _, col_form, _ = st.columns([1, 2, 1])
    with col_form:
        with st.form("travel_form"):
            st.markdown("<h3 style='text-align:center;color:#22d3ee;font-family:Sora,sans-serif;font-size:1.3rem;margin-bottom:24px;'>Where are you headed?</h3>", unsafe_allow_html=True)
            col1, col2 = st.columns(2)
            with col1:
                dest = st.text_input("📍 Destination", placeholder="e.g. Kyoto, Japan", value="Kyoto, Japan")
                days = st.text_input("📅 Duration (days)", placeholder="e.g. 5", value="5")
            with col2:
                budget = st.text_input("💳 Budget", placeholder="e.g. Medium, Luxury", value="Medium")
                interests = st.text_input("🎯 Interests", placeholder="e.g. Culture and Food", value="Culture and Food")
            submitted = st.form_submit_button("Generate My Itinerary →")

    # ── Result ────────────────────────────────────────────────────
    if submitted:
        app = build_multi_agent_system()
        initial_state = {
            "destination": dest,
            "days": days,
            "budget": budget,
            "user_requests": interests,
            "attraction_ideas": "",
            "cost_analysis": "",
            "draft_itinerary": "",
            "final_itinerary": "",
        }

        _, col_result, _ = st.columns([1, 3, 1])
        with col_result:
            with st.status("✈️ Agents are planning your trip…", expanded=True) as status:
                try:
                    final_state = app.invoke(initial_state)
                    status.update(label="🎉 Your itinerary is ready!", state="complete", expanded=False)
                    st.markdown(f"<div class='result-title'>Your {days}-Day Trip to {dest}</div>", unsafe_allow_html=True)
                    st.markdown(final_state["final_itinerary"])
                    st.balloons()
                except Exception as e:
                    status.update(label="Something went wrong", state="error", expanded=False)
                    st.error(f"❌ Pipeline error: {e}")

if __name__ == "__main__":
    main()
