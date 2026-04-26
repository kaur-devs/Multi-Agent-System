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
    st.set_page_config(page_title="LazyPlanner", page_icon="🌍", layout="wide", initial_sidebar_state="collapsed")
    
    # Custom CSS for a beautiful, dynamic aesthetic
    st.markdown("""
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&family=Playfair+Display:ital,wght@0,600;1,600&display=swap');
            
            /* Background Gradient */
            .stApp {
                background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 100%);
                color: #f8fafc;
                font-family: 'Outfit', sans-serif;
            }
            
            /* Custom Headers */
            .title-text {
                font-family: 'Playfair Display', serif;
                background: linear-gradient(to right, #a855f7, #ec4899, #f59e0b);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
                text-align: center;
                font-size: 5rem !important;
                font-weight: 800;
                margin-bottom: 0px !important;
                padding-bottom: 0px !important;
                animation: fadeInDown 1s ease-out;
            }
            
            /* Tagline */
            p.tagline {
                text-align: center;
                font-size: 1.4rem;
                font-weight: 300;
                color: #cbd5e1;
                margin-top: -10px;
                margin-bottom: 40px;
                animation: fadeInUp 1s ease-out 0.2s both;
            }
            
            /* Form Container */
            div[data-testid="stForm"] {
                background: rgba(255, 255, 255, 0.03) !important;
                backdrop-filter: blur(15px) !important;
                -webkit-backdrop-filter: blur(15px) !important;
                border: 1px solid rgba(255, 255, 255, 0.1) !important;
                border-radius: 20px !important;
                padding: 40px !important;
                box-shadow: 0 10px 40px rgba(0, 0, 0, 0.2) !important;
                animation: fadeInUp 1s ease-out 0.4s both;
            }
            
            /* Text Inputs */
            .stTextInput>div>div>input {
                background-color: rgba(0, 0, 0, 0.2) !important;
                color: white !important;
                border: 1px solid rgba(255, 255, 255, 0.1) !important;
                border-radius: 10px !important;
                padding: 12px 15px !important;
                font-size: 1rem !important;
                transition: all 0.3s ease;
            }
            .stTextInput>div>div>input:focus {
                border-color: #a855f7 !important;
                box-shadow: 0 0 12px rgba(168, 85, 247, 0.4) !important;
                background-color: rgba(0, 0, 0, 0.4) !important;
            }
            
            /* Labels */
            label {
                color: #e2e8f0 !important;
                font-weight: 400 !important;
                font-size: 1.05rem !important;
                font-family: 'Outfit', sans-serif !important;
            }
            
            /* Submit Button Wrapper */
            div[data-testid="stFormSubmitButton"] > button {
                background: linear-gradient(90deg, #ec4899 0%, #8b5cf6 100%) !important;
                color: white !important;
                font-weight: 600 !important;
                font-size: 1.1rem !important;
                border: none !important;
                border-radius: 30px !important;
                padding: 12px 30px !important;
                transition: all 0.3s ease !important;
                width: 100% !important;
                margin-top: 15px !important;
                text-transform: uppercase;
                letter-spacing: 1px;
                box-shadow: 0 4px 15px rgba(236, 72, 153, 0.3) !important;
            }
            div[data-testid="stFormSubmitButton"] > button:hover {
                transform: translateY(-3px) !important;
                box-shadow: 0 8px 25px rgba(236, 72, 153, 0.6) !important;
                background: linear-gradient(90deg, #f472b6 0%, #a855f7 100%) !important;
            }
            div[data-testid="stFormSubmitButton"] p {
                font-size: 1.2rem;
            }
            
            /* Keyframes */
            @keyframes fadeInDown {
                from { opacity: 0; transform: translateY(-20px); }
                to { opacity: 1; transform: translateY(0); }
            }
            @keyframes fadeInUp {
                from { opacity: 0; transform: translateY(20px); }
                to { opacity: 1; transform: translateY(0); }
            }
            
            /* Hide Streamlit components */
            #MainMenu {visibility: hidden;}
            footer {visibility: hidden;}
            header {visibility: hidden;}
        </style>
    """, unsafe_allow_html=True)
    
    # Title Section
    st.markdown("<h1 class='title-text'>LazyPlanner</h1>", unsafe_allow_html=True)
    st.markdown("<p class='tagline'>Turning <em>'Where to go?'</em> into <em>'Let's go!'</em> 🌍✨</p>", unsafe_allow_html=True)
    
    if not os.getenv("GOOGLE_API_KEY"):
        st.error("❌ Error: GOOGLE_API_KEY environment variable is missing. Please check your .env file.")
        return

    # Use layout columns to center the form
    _, col_form, _ = st.columns([1, 2, 1])
    
    with col_form:
        with st.form("travel_form"):
            st.markdown("<h3 style='text-align: center; color: white; font-weight: 300; margin-bottom: 20px;'>Plan Your Next Adventure</h3>", unsafe_allow_html=True)
            col1, col2 = st.columns(2)
            with col1:
                dest = st.text_input("🌍 Destination", placeholder="e.g. Kyoto, Japan", value="Kyoto, Japan")
                days = st.text_input("⏳ Duration in Days", placeholder="e.g. 5", value="5")
            with col2:
                budget = st.text_input("💰 Budget", placeholder="e.g. Medium, Luxury", value="Medium")
                interests = st.text_input("❤️ Key Interests", placeholder="e.g. Culture and Food", value="Culture and Food")
                
            submitted = st.form_submit_button("Generate Itinerary 🚀")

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
            "final_itinerary": ""
        }
        
        _, col_result, _ = st.columns([1, 3, 1])
        with col_result:
            with st.status("🔮 Orchestrating Travel Agents...", expanded=True) as status:
                try:
                    final_state = app.invoke(initial_state)
                    status.update(label="✨ Itinerary Generated Successfully! ✨", state="complete", expanded=False)
                    
                    st.divider()
                    st.markdown(f"<h2 style='text-align: center; background: linear-gradient(to right, #a855f7, #ec4899); -webkit-background-clip: text; -webkit-text-fill-color: transparent; margin-bottom: 30px;'>Your Personalized Itinerary for {dest}</h2>", unsafe_allow_html=True)
                    st.markdown(final_state["final_itinerary"])
                    st.balloons()
                    
                except Exception as e:
                    status.update(label="Pipeline Failed", state="error", expanded=False)
                    st.error(f"❌ Pipeline crashed: {e}")

if __name__ == "__main__":
    main()
