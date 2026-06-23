import streamlit as st

def apply_custom_theme():
    """Injects custom CSS to style the Streamlit dashboard with a premium dark glassmorphism theme."""
    st.markdown("""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;700&family=JetBrains+Mono:wght@400;700&display=swap');
        
        /* Apply fonts */
        html, body, [class*="css"]  {
            font-family: 'Outfit', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
        }
        code, pre, [class*="mono"] {
            font-family: 'JetBrains Mono', monospace !important;
        }
        
        /* Main background & container styling */
        .stApp {
            background: radial-gradient(circle at 10% 20%, rgba(16, 20, 32, 1) 0%, rgba(10, 12, 18, 1) 100%);
            color: #E2E8F0;
        }
        
        /* Glassmorphic cards */
        .glass-card {
            background: rgba(30, 41, 59, 0.45);
            backdrop-filter: blur(12px);
            -webkit-backdrop-filter: blur(12px);
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 16px;
            padding: 24px;
            margin-bottom: 20px;
            box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
            transition: all 0.3s cubic-bezier(0.25, 0.8, 0.25, 1);
        }
        
        .glass-card:hover {
            border-color: rgba(255, 255, 255, 0.15);
            transform: translateY(-2px);
            box-shadow: 0 12px 40px 0 rgba(0, 0, 0, 0.5);
        }
        
        /* Alert glowing card */
        .alert-card {
            background: rgba(153, 27, 27, 0.2);
            backdrop-filter: blur(12px);
            border: 1px solid rgba(239, 68, 68, 0.3);
            box-shadow: 0 0 15px rgba(239, 68, 68, 0.15);
            animation: pulse 2s infinite alternate;
        }
        
        .alert-card:hover {
            border-color: rgba(239, 68, 68, 0.6);
            box-shadow: 0 0 25px rgba(239, 68, 68, 0.3);
        }
        
        @keyframes pulse {
            0% { box-shadow: 0 0 10px rgba(239, 68, 68, 0.1); }
            100% { box-shadow: 0 0 22px rgba(239, 68, 68, 0.35); }
        }
        
        /* Custom titles */
        .glow-text {
            color: #FFFFFF;
            text-shadow: 0 0 10px rgba(255, 255, 255, 0.5), 0 0 20px rgba(59, 130, 246, 0.3);
            font-weight: 700;
        }
        
        .glow-text-neon {
            color: #06B6D4;
            text-shadow: 0 0 10px rgba(6, 182, 212, 0.4), 0 0 20px rgba(6, 182, 212, 0.2);
            font-weight: 700;
        }
        
        .glow-text-alert {
            color: #EF4444;
            text-shadow: 0 0 10px rgba(239, 68, 68, 0.4);
            font-weight: 700;
        }
        
        /* Metric styling */
        div[data-testid="stMetricValue"] {
            font-size: 32px;
            font-weight: 700;
            color: #F8FAFC;
        }
        
        div[data-testid="stMetricDelta"] {
            font-weight: 600;
        }
        
        /* Sidebar styling override */
        section[data-testid="stSidebar"] {
            background-color: rgba(15, 23, 42, 0.95);
            border-right: 1px solid rgba(255, 255, 255, 0.05);
        }
        
        /* Custom buttons styling */
        .stButton>button {
            background: linear-gradient(135deg, #0284C7 0%, #0369A1 100%);
            color: white;
            border: none;
            border-radius: 8px;
            padding: 8px 16px;
            font-weight: 600;
            transition: all 0.2s ease;
            box-shadow: 0 4px 12px rgba(2, 132, 199, 0.3);
        }
        
        .stButton>button:hover {
            background: linear-gradient(135deg, #0ea5e9 0%, #0284c7 100%);
            box-shadow: 0 6px 16px rgba(2, 132, 199, 0.5);
            transform: translateY(-1px);
        }
        
        /* Tab styling */
        button[data-baseweb="tab"] {
            font-size: 16px;
            font-weight: 600;
            color: #94A3B8;
            border-bottom: 2px solid transparent;
            padding: 12px 18px;
            transition: all 0.2s;
        }
        
        button[data-baseweb="tab"]:hover {
            color: #E2E8F0;
        }
        
        button[data-baseweb="tab"][aria-selected="true"] {
            color: #38BDF8 !important;
            border-bottom: 2px solid #38BDF8 !important;
            background-color: rgba(56, 189, 248, 0.05);
            border-top-left-radius: 8px;
            border-top-right-radius: 8px;
        }
        
        /* Grid container */
        .grid-3 {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 16px;
        }
        
        /* Status badge */
        .badge {
            padding: 4px 8px;
            border-radius: 6px;
            font-size: 12px;
            font-weight: 700;
            text-transform: uppercase;
        }
        .badge-fraud {
            background-color: rgba(239, 68, 68, 0.2);
            color: #EF4444;
            border: 1px solid rgba(239, 68, 68, 0.4);
        }
        .badge-legit {
            background-color: rgba(34, 197, 94, 0.2);
            color: #22C55E;
            border: 1px solid rgba(34, 197, 94, 0.4);
        }
        </style>
    """, unsafe_allow_html=True)
