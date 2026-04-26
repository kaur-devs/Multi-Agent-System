# LazyPlanner 🌍

> Turning *"Where to go?"* into *"Let's go!"* — powered by a pipeline of 4 specialized AI agents.

## What is this?

LazyPlanner is a **multi-agent AI travel planner** built with LangGraph and Google Gemini. Instead of using a single AI prompt for everything, it chains four specialized agents together — each one focused on a specific job — to produce a detailed, realistic, and beautifully written travel itinerary.

## How it works

```
Your Input → [Agent 1] → [Agent 2] → [Agent 3] → [Agent 4] → Itinerary
```

| Agent | Role | Output |
|---|---|---|
| 🕵️ Destination Expert | Researches top attractions based on your interests | List of recommended places |
| 💰 Budget Analyst | Estimates realistic daily costs for food, transport, activities | Cost breakdown |
| 🗺️ Logistics Manager | Sequences attractions into an efficient day-by-day schedule | Draft itinerary |
| ✍️ Travel Writer | Rewrites everything as an engaging, polished travel guide | Final markdown output |

Each agent reads the previous agent's output from a **shared state** and adds its own layer — no agent has to do everything, so each one does its job well.

## Tech Stack

| Component | Tool |
|---|---|
| AI Model | Google Gemini 2.5 Flash Lite (free tier) |
| Agent Orchestration | LangGraph |
| LLM Framework | LangChain |
| Frontend | Streamlit |
| API Key Management | python-dotenv |

## Project Structure

```
Travel Planner/
├── multi_agent_system.py   # All agents, graph, and Streamlit UI
├── requirements.txt        # Dependencies
├── .env                    # Your API key (never commit this)
├── .env.example            # Safe template to share
└── .gitignore
```

## Setup & Run

### 1. Get a free API key

Go to [Google AI Studio](https://aistudio.google.com) → Sign in → Get API Key.  
It's free with no billing required.

### 2. Navigate to the project

```powershell
cd "Multi-Agent/Travel Planner"
```

### 3. Install dependencies

```powershell
pip install -r requirements.txt
```

### 4. Add your API key

Create a `.env` file in this folder:

```powershell
GOOGLE_API_KEY=your_key_here
```

### 5. Run

```powershell
streamlit run multi_agent_system.py
```

Browser opens at `http://localhost:8501`.

## Usage

Fill in the form and click **Generate Itinerary**:

| Field | Example |
|---|---|
| Destination | `Tokyo, Japan` |
| Duration | `5` |
| Budget | `Medium` |
| Interests | `Street food and anime culture` |

The four agents fire in sequence (watch the terminal for progress), and the full itinerary appears on screen when complete.

## Key Concepts Demonstrated

- **Multi-agent pipeline** — complex tasks broken into focused sub-tasks
- **Shared state** — agents communicate via a `TypedDict` state object, not direct calls
- **LangGraph orchestration** — nodes + edges define the execution graph
- **Temperature tuning** — logic agents use `0.2` for accuracy; the writer uses `0.7` for creativity
- **Separation of concerns** — adding or swapping an agent doesn't affect the rest of the pipeline
