import streamlit as st
import pandas as pd
import numpy as np
import sqlite3
import os
import time
import joblib
import plotly.express as px
import plotly.graph_objects as go
import networkx as nx
import json
from datetime import datetime

from utils.styling import apply_custom_theme
from utils.email_alert import send_alert
from streaming_sim import generate_live_transaction, score_transaction, insert_streamed_transaction

# Set page config
st.set_page_config(
    page_title="FinShield | Financial Fraud Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Apply custom CSS styling
apply_custom_theme()

# Title banner
st.markdown('<h1 class="glow-text-neon" style="text-align: center; margin-bottom: 5px;">🛡️ FinShield Platform</h1>', unsafe_allow_html=True)
st.markdown('<p style="text-align: center; color: #94A3B8; font-size: 16px; margin-bottom: 25px;">Real-Time Financial Fraud Monitoring & Analytics Dashboard</p>', unsafe_allow_html=True)

# Check assets
db_exists = os.path.exists("data/fraud_detection.db")
models_exist = os.path.exists("models/fraud_detection_models.joblib")

@st.cache_resource
def load_ml_assets():
    if models_exist:
        return joblib.load("models/fraud_detection_models.joblib")
    return None

assets = load_ml_assets()

# Sidebar controls (removed dataset selector, focused strictly on Fraud Detection.xlsx)
st.sidebar.markdown('<h3 class="glow-text-neon">⚙️ Dashboard Controls</h3>', unsafe_allow_html=True)
alert_threshold = st.sidebar.slider("Fraud Risk Alert Threshold", 0.10, 0.95, 0.75, 0.05, 
                                    help="Transactions with XGBoost risk score above this will trigger alerts.")

if not (db_exists and models_exist):
    st.warning("⚠️ **System Initialization Required:** SQLite database or trained model assets are missing.")
    
    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.subheader("Step 1: Run ETL Pipeline")
        st.write("Process Fraud Detection.xlsx, execute categorical maps, time engineering, balance discrepancies, and load into SQLite.")
        if st.button("Run ETL Pipeline", use_container_width=True):
            with st.spinner("Processing ETL..."):
                from etl import run_etl
                run_etl('fraud_detection_excel')
                st.success("ETL successful!")
                st.rerun()
        st.markdown('</div>', unsafe_allow_html=True)
        
    with col2:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.subheader("Step 2: Train ML Models")
        st.write("Train supervised models & unsupervised anomaly detectors on the dataset features.")
        if st.button("Train Models", use_container_width=True, disabled=not db_exists):
            with st.spinner("Training models..."):
                from models import train_and_evaluate_models
                train_and_evaluate_models()
                st.success("All models successfully trained!")
                st.cache_resource.clear()
                st.rerun()
        st.markdown('</div>', unsafe_allow_html=True)

else:
    # Load assets
    models_dict = assets['models']
    scaler = assets['scaler']
    features_list = assets['features']
    metrics = assets['metrics_summary']
    
    # Establish SQLite connection
    conn = sqlite3.connect("data/fraud_detection.db", check_same_thread=False)
    
    # Load category mappings
    cursor = conn.cursor()
    cursor.execute("SELECT value FROM metadata WHERE key = 'mappings'")
    metadata = json.loads(cursor.fetchone()[0])
    
    encodings = metadata['encodings']
    config = metadata['config']
    type_map = encodings['type_map']
    acct_map = encodings['acct_type_map']
    branch_map = encodings['branch_map']
    
    # Define tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "🚨 Real-Time Monitor", 
        "📊 Historical Insights", 
        "🧠 Model Hub & Sandbox", 
        "🕸️ Network Analysis", 
        "⚙️ Control & Retrain"
    ])
    
    # ------------------ TAB 1: REAL-TIME MONITOR ------------------
    with tab1:
        st.markdown('<h3 class="glow-text">🚨 Live Transaction Streaming Monitor</h3>', unsafe_allow_html=True)
        st.write("Ingesting live credit and transfer events. Calculating rolling customer histories and multi-model fraud checks on-the-fly.")
        
        # Initialize session states
        if 'streaming' not in st.session_state:
            st.session_state.streaming = False
        if 'processed_txs' not in st.session_state:
            st.session_state.processed_txs = []
        if 'alerts' not in st.session_state:
            st.session_state.alerts = []
        if 'totals' not in st.session_state:
            st.session_state.totals = {'count': 0, 'fraud': 0, 'sum_amt': 0.0, 'avg_score': 0.0}
            
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            if st.session_state.streaming:
                if st.button("⏸️ Pause Live Stream", use_container_width=True):
                    st.session_state.streaming = False
                    st.rerun()
            else:
                if st.button("▶️ Start Live Stream", use_container_width=True):
                    st.session_state.streaming = True
                    st.rerun()
        with c2:
            if st.button("🧹 Reset Stream Logs", use_container_width=True):
                st.session_state.processed_txs = []
                st.session_state.alerts = []
                st.session_state.totals = {'count': 0, 'fraud': 0, 'sum_amt': 0.0, 'avg_score': 0.0}
                st.rerun()
        with c3:
            inject_fraud = st.button("🔥 Inject Fraud Scenario", use_container_width=True, 
                                     help="Forces the next streamed transaction to be a fraud case from the dataset.")
        with c4:
            enable_sound = st.checkbox("🔊 Sound Alerts", value=True)
            
        st.markdown("---")
        
        # Compute metrics
        total_count = st.session_state.totals['count']
        fraud_count = st.session_state.totals['fraud']
        fraud_rate = (fraud_count / total_count * 100) if total_count > 0 else 0.0
        avg_score = st.session_state.totals['avg_score']
        
        m_col1, m_col2, m_col3, m_col4 = st.columns(4)
        with m_col1:
            st.markdown(f"""
                <div class="glass-card" style="text-align: center; padding: 15px;">
                    <p style="color: #94A3B8; margin-bottom: 5px; font-weight: 500;">STREAM COUNT</p>
                    <h2 style="color: #F8FAFC; margin: 0; font-size: 32px;">{total_count}</h2>
                </div>
            """, unsafe_allow_html=True)
        with m_col2:
            st.markdown(f"""
                <div class="glass-card" style="text-align: center; padding: 15px;">
                    <p style="color: #94A3B8; margin-bottom: 5px; font-weight: 500;">FLAGGED FRAUD</p>
                    <h2 style="color: #EF4444; margin: 0; font-size: 32px;">{fraud_count}</h2>
                </div>
            """, unsafe_allow_html=True)
        with m_col3:
            st.markdown(f"""
                <div class="glass-card" style="text-align: center; padding: 15px;">
                    <p style="color: #94A3B8; margin-bottom: 5px; font-weight: 500;">LIVE FRAUD RATE</p>
                    <h2 style="color: #F59E0B; margin: 0; font-size: 32px;">{fraud_rate:.2f}%</h2>
                </div>
            """, unsafe_allow_html=True)
        with m_col4:
            st.markdown(f"""
                <div class="glass-card" style="text-align: center; padding: 15px;">
                    <p style="color: #94A3B8; margin-bottom: 5px; font-weight: 500;">AVG RISK SCORE</p>
                    <h2 style="color: #38BDF8; margin: 0; font-size: 32px;">{avg_score*100:.1f}%</h2>
                </div>
            """, unsafe_allow_html=True)
            
        s_col1, s_col2 = st.columns([2, 1.2])
        with s_col1:
            st.markdown("#### Live Ingestion Feed")
            tx_feed_placeholder = st.empty()
        with s_col2:
            st.markdown("#### Active Critical Alerts")
            alert_feed_placeholder = st.empty()
            
        # Streaming logic loop
        if st.session_state.streaming or inject_fraud:
            force_f = True if inject_fraud else None
            
            # Fetch sample transaction
            tx = generate_live_transaction(force_fraud=force_f)
            
            # Score transaction
            feats, scores = score_transaction(tx, models_dict, scaler, features_list, conn)
            tx['features'] = feats
            tx['risk_scores'] = scores
            
            # Prediction
            primary_score = scores['xgboost']
            is_fraud_pred = 1 if primary_score >= alert_threshold else 0
            tx['is_fraud_pred'] = is_fraud_pred
            
            # Insert back to SQLite
            insert_streamed_transaction(tx, is_fraud_pred, conn)
            
            # Update history logs
            st.session_state.processed_txs.insert(0, tx)
            if len(st.session_state.processed_txs) > 25:
                st.session_state.processed_txs.pop()
                
            if is_fraud_pred == 1:
                st.session_state.alerts.insert(0, tx)
                if len(st.session_state.alerts) > 10:
                    st.session_state.alerts.pop()
                st.session_state.totals['fraud'] += 1
                
                # Send email alert
                send_alert(tx)
                
                if enable_sound:
                    st.markdown("""
                        <audio autoplay>
                            <source src="https://actions.google.com/sounds/v1/alarms/digital_watch_alarm_long.ogg" type="audio/ogg">
                        </audio>
                    """, unsafe_allow_html=True)
                    
            st.session_state.totals['count'] += 1
            st.session_state.totals['sum_amt'] += tx['amount']
            curr_avg = st.session_state.totals['avg_score']
            n = st.session_state.totals['count']
            st.session_state.totals['avg_score'] = curr_avg + (primary_score - curr_avg) / n
            
            time.sleep(0.8)
            if inject_fraud:
                inject_fraud = False
            if st.session_state.streaming:
                st.rerun()
                
        # Draw live cards
        with tx_feed_placeholder.container():
            if len(st.session_state.processed_txs) == 0:
                st.info("Start the Live Stream above to begin ingesting transaction rows.")
            else:
                for item in st.session_state.processed_txs[:8]:
                    is_f = item['is_fraud_pred'] == 1
                    card_class = "alert-card" if is_f else ""
                    badge_html = '<span class="badge badge-fraud">FRAUD</span>' if is_f else '<span class="badge badge-legit">SAFE</span>'
                    
                    st.markdown(f"""
                        <div class="glass-card {card_class}" style="padding: 12px; margin-bottom: 8px;">
                            <div style="display: flex; justify-content: space-between; align-items: center;">
                                <div>
                                    <strong style="font-size: 15px; color: #FFFFFF;">Origin Account: {item['nameOrig']}</strong>
                                    <span style="margin-left: 10px; color: #94A3B8; font-size: 12px;">{item['date_of_transaction']}</span>
                                </div>
                                {badge_html}
                            </div>
                            <div style="display: grid; grid-template-columns: repeat(4, 1fr); margin-top: 8px; font-size: 13px;">
                                <div><span style="color: #64748B;">Dest Account:</span> <br/><strong>{item['nameDest']}</strong></div>
                                <div><span style="color: #64748B;">Amount:</span> <br/><strong style="color: #38BDF8;">${item['amount']:.2f}</strong></div>
                                <div><span style="color: #64748B;">Branch:</span> <br/><strong>{item['branch']}</strong></div>
                                <div><span style="color: #64748B;">Risk Score:</span> <br/><strong style="color: {'#EF4444' if is_f else '#10B981'};">{item['risk_scores']['xgboost']*100:.1f}%</strong></div>
                            </div>
                        </div>
                    """, unsafe_allow_html=True)
                    
        # Draw alerts feed
        with alert_feed_placeholder.container():
            if len(st.session_state.alerts) == 0:
                st.success("✅ No critical fraud alerts triggered in current streaming session.")
            else:
                for idx, alert in enumerate(st.session_state.alerts[:4]):
                    st.markdown(f"""
                        <div class="glass-card alert-card" style="padding: 12px; margin-bottom: 8px;">
                            <div style="display:flex; justify-content: space-between;">
                                <span style="font-weight: 700; color: #EF4444;">🚨 RISK: {alert['risk_scores']['xgboost']*100:.1f}%</span>
                                <span style="font-size: 11px; color: #EF4444;">{alert['date_of_transaction'].split()[1]}</span>
                            </div>
                            <div style="margin-top: 5px; font-size: 12px;">
                                Origin account <strong>{alert['nameOrig']}</strong> sent <strong>${alert['amount']:.2f}</strong> to <strong>{alert['nameDest']}</strong> ({alert['branch']}).<br/>
                                <span style="color: #FDA4AF; font-size: 11px;">Trigger: {
                                    'Account balance discrepancy detected' if alert['features']['balance_diff_orig'] != 0 else 
                                    ('Unusually high amount velocity' if alert['features']['amount_velocity'] > 10000 else 'Multi-model anomaly check flagged')
                                }</span>
                            </div>
                        </div>
                    """, unsafe_allow_html=True)
                    
                    sub_col1, sub_col2, sub_col3 = st.columns(3)
                    with sub_col1:
                        if st.button("🔒 Freeze Account", key=f"freeze_{alert['nameOrig']}_{idx}", use_container_width=True):
                            st.toast(f"Account {alert['nameOrig']} has been locked.", icon="🔒")
                    with sub_col2:
                        if st.button("🔍 Investigate", key=f"inv_{alert['nameOrig']}_{idx}", use_container_width=True):
                            st.toast(f"Case details logged for account {alert['nameOrig']}.", icon="🔍")
                    with sub_col3:
                        if st.button("✅ Dismiss Alert", key=f"dec_{alert['nameOrig']}_{idx}", use_container_width=True):
                            st.toast(f"Alert marked as false positive.", icon="✅")
                            
    # ------------------ TAB 2: HISTORICAL INSIGHTS ------------------
    with tab2:
        st.markdown('<h3 class="glow-text">📊 Historical Transaction Insights</h3>', unsafe_allow_html=True)
        st.write("Aggregated analysis of the database transactions containing historical and labels columns.")
        
        df_hist = pd.read_sql("SELECT * FROM transactions", conn)
        
        col_g1, col_g2 = st.columns(2)
        with col_g1:
            # Graph 1: Transaction Type vs Fraud Count
            type_summary = df_hist.groupby('type')['is_fraud'].agg(['count', 'sum']).reset_index()
            type_summary['fraud_rate'] = (type_summary['sum'] / type_summary['count']) * 100
            
            fig_type = px.bar(
                type_summary, 
                x='type', 
                y='sum', 
                title='Historical Fraud Counts by Transaction Type',
                labels={'type': 'Transaction Type', 'sum': 'Fraud Count'},
                color='fraud_rate',
                color_continuous_scale='Reds',
                template='plotly_dark'
            )
            fig_type.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font_family='Outfit'
            )
            st.plotly_chart(fig_type, use_container_width=True)
            
        with col_g2:
            # Graph 2: Top 10 Branches by Fraud Count
            branch_summary = df_hist.groupby('branch')['is_fraud'].sum().reset_index()
            branch_summary = branch_summary.sort_values(by='is_fraud', ascending=False).head(10)
            
            fig_branch = px.bar(
                branch_summary,
                y='branch',
                x='is_fraud',
                orientation='h',
                title='Top 10 High-Risk Branch Countries (Fraud count)',
                labels={'branch': 'Branch Country', 'is_fraud': 'Fraud Cases'},
                template='plotly_dark'
            )
            fig_branch.update_traces(marker_color='#EF4444')
            fig_branch.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font_family='Outfit'
            )
            st.plotly_chart(fig_branch, use_container_width=True)
            
        col_g3, col_g4 = st.columns(2)
        with col_g3:
            # Graph 3: Amount distributions
            fig_amount = px.box(
                df_hist,
                x='is_fraud',
                y='amount',
                color='is_fraud',
                title='Transaction Amount Distribution (Legit vs Fraud)',
                labels={'is_fraud': 'Is Fraudulent', 'amount': 'Amount ($)'},
                color_discrete_map={0: '#10B981', 1: '#EF4444'},
                points="outliers",
                log_y=True,
                template='plotly_dark'
            )
            fig_amount.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font_family='Outfit'
            )
            st.plotly_chart(fig_amount, use_container_width=True)
            
        with col_g4:
            # Graph 4: Correlation Matrix Heatmap of numerical columns
            num_cols = ['step', 'amount', 'oldbalanceOrg', 'newbalanceOrig', 'oldbalanceDest', 'newbalanceDest', 'unusuallogin', 'is_fraud']
            corr = df_hist[num_cols].corr()
            
            fig_corr = px.imshow(
                corr,
                text_auto='.2f',
                aspect="auto",
                title="Correlation Heatmap of Key Columns",
                color_continuous_scale='RdBu_r',
                template='plotly_dark'
            )
            fig_corr.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font_family='Outfit'
            )
            st.plotly_chart(fig_corr, use_container_width=True)
            
    # ------------------ TAB 3: MODEL SANDBOX & HUB ------------------
    with tab3:
        st.markdown('<h3 class="glow-text">🧠 Model Evaluation & Interactive Sandbox</h3>', unsafe_allow_html=True)
        
        # Performance Summary graph
        st.subheader("Model Comparison Metrics")
        comp_data = []
        for model_name, m_vals in metrics.items():
            comp_data.append({
                'Model': model_name.upper().replace('_', ' '),
                'Precision': m_vals['precision'],
                'Recall': m_vals['recall'],
                'F1-Score': m_vals['f1_score'],
                'ROC-AUC': m_vals['roc_auc']
            })
        df_comp = pd.DataFrame(comp_data)
        
        fig_comp = px.bar(
            df_comp.melt(id_vars='Model', var_name='Metric', value_name='Score'),
            x='Model',
            y='Score',
            color='Metric',
            barmode='group',
            color_discrete_sequence=['#38BDF8', '#34D399', '#F472B6', '#FBBF24'],
            template='plotly_dark',
            title="Supervised & Unsupervised Model Performance Summary"
        )
        fig_comp.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font_family='Outfit'
        )
        st.plotly_chart(fig_comp, use_container_width=True)
        
        st.markdown("---")
        
        # Interactive Sandbox Section
        st.subheader("🔬 Real-Time Fraud Sandbox (Inference Playground)")
        st.write("Construct a custom transaction row below to see how all models predict and rate the fraud risk in real-time.")
        
        sand_col1, sand_col2 = st.columns([1.5, 2])
        with sand_col1:
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.markdown("##### Custom Transaction Attributes")
            
            s_amount = st.slider("Transaction Amount ($)", 1.0, 50000.0, 1500.0, 10.0)
            s_type = st.selectbox("Transaction Type", list(type_map.keys()))
            s_acct_type = st.selectbox("Account Type", list(acct_map.keys()))
            s_branch = st.selectbox("Branch Country", list(branch_map.keys())[:20])
            
            sc1, sc2 = st.columns(2)
            with sc1:
                s_old_bal = st.number_input("Origin Old Balance ($)", value=25000.0)
                s_new_bal = st.number_input("Origin New Balance ($)", value=23500.0)
            with sc2:
                s_old_bal_dest = st.number_input("Dest Old Balance ($)", value=0.0)
                s_new_bal_dest = st.number_input("Dest New Balance ($)", value=1500.0)
                
            s_unusuallogin = st.slider("Unusual Login Score", 0, 20, 2)
            s_flagged = st.selectbox("Is Flagged Fraud", [0, 1])
            s_step = st.slider("Step Count (Hours from start)", 1, 1000, 30)
            s_time_diff = st.slider("Seconds since previous transaction", 5, 86400, 3600)
            s_dest_sharing = st.slider("Dest Account Sharing (customer degree)", 1, 50, 1)
            
            st.markdown('</div>', unsafe_allow_html=True)
            
        with sand_col2:
            st.markdown('<div class="glass-card" style="height: 100%;">', unsafe_allow_html=True)
            st.markdown("##### Prediction Results")
            
            # Map categories
            type_encoded = type_map[s_type]
            acct_encoded = acct_map[s_acct_type]
            branch_encoded = branch_map[s_branch]
            
            hour = (s_step % 24)
            hour_sin = np.sin(2 * np.pi * hour / 24.0)
            hour_cos = np.cos(2 * np.pi * hour / 24.0)
            day_of_week = int(s_step / 24) % 7
            
            balance_diff_orig = s_old_bal - s_new_bal - s_amount
            balance_diff_dest = s_new_bal_dest - s_old_bal_dest - s_amount
            amt_vel = s_amount / (s_time_diff / 3600.0)
            
            user_inputs = {
                'step': s_step,
                'amount': s_amount,
                'oldbalanceOrg': s_old_bal,
                'newbalanceOrig': s_new_bal,
                'oldbalanceDest': s_old_bal_dest,
                'newbalanceDest': s_new_bal_dest,
                'unusuallogin': s_unusuallogin,
                'isFlaggedFraud': s_flagged,
                'type_encoded': type_encoded,
                'acct_type_encoded': acct_encoded,
                'branch_encoded': branch_encoded,
                'hour_sin': hour_sin,
                'hour_cos': hour_cos,
                'day_of_week': day_of_week,
                'balance_diff_orig': balance_diff_orig,
                'balance_diff_dest': balance_diff_dest,
                'time_diff': s_time_diff,
                'amount_velocity': amt_vel,
                'cust_tx_count_24h': 2 if s_amount > 5000 else 1,
                'cust_avg_amount_24h': s_amount,
                'orig_sharing_coeff': 1,
                'dest_sharing_coeff': s_dest_sharing
            }
            
            features_df = pd.DataFrame([user_inputs])[features_list]
            features_scaled = scaler.transform(features_df)
            
            # Predict
            sand_scores = {}
            for name, model in models_dict.items():
                if name in ['logistic_regression', 'random_forest', 'xgboost']:
                    sand_scores[name] = model.predict_proba(features_scaled)[0, 1]
                elif name == 'isolation_forest':
                    if_score = -model.decision_function(features_scaled)[0]
                    sand_scores[name] = float(np.clip((if_score + 0.5) / 1.0, 0, 1))
                elif name == 'autoencoder':
                    ae_score = model.decision_function(features_scaled)[0]
                    sand_scores[name] = float(np.clip(ae_score * 5.0, 0, 1))
                elif name == 'one_class_svm':
                    oc_score = -model.decision_function(features_scaled)[0]
                    sand_scores[name] = float(np.clip((oc_score + 0.5) / 1.0, 0, 1))
                    
            for m_name, score in sand_scores.items():
                is_alert = score >= alert_threshold
                color = "#EF4444" if is_alert else "#10B981"
                st.markdown(f"""
                    <div style="margin-bottom: 15px;">
                        <div style="display:flex; justify-content: space-between; font-weight: 600; font-size: 14px;">
                            <span>{m_name.upper().replace('_', ' ')}</span>
                            <span style="color: {color};">{score*100:.1f}% Risk {'🚨' if is_alert else ''}</span>
                        </div>
                        <div style="background-color: rgba(255,255,255,0.05); border-radius: 4px; height: 10px; overflow: hidden; margin-top: 5px;">
                            <div style="background-color: {color}; width: {score*100}%; height: 100%;"></div>
                        </div>
                    </div>
                """, unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)
            
    # ------------------ TAB 4: GRAPH-BASED NETWORK ANALYSIS ------------------
    with tab4:
        st.markdown('<h3 class="glow-text">🕸️ Graph-Based Fraud Network Analysis</h3>', unsafe_allow_html=True)
        st.write("Identifies suspicious networks (fraud rings) sharing accounts or routing transfers to known mule accounts.")
        
        # Load top destination accounts that have at least one fraud case
        mule_query = """
            SELECT nameDest, COUNT(DISTINCT nameOrig) as origin_count
            FROM transactions
            WHERE nameDest IN (SELECT DISTINCT nameDest FROM transactions WHERE is_fraud = 1)
            GROUP BY nameDest
            ORDER BY origin_count DESC
            LIMIT 8
        """
        mules_df = pd.read_sql(mule_query, conn)
        mule_list = mules_df['nameDest'].tolist()
        
        # Build network of all transactions involving these mule hubs
        placeholders = ",".join(["?"] * len(mule_list))
        df_net = pd.read_sql(f"""
            SELECT nameOrig, nameDest, is_fraud, amount 
            FROM transactions 
            WHERE nameDest IN ({placeholders})
        """, conn, params=mule_list)
        
        G = nx.Graph()
        for _, row in df_net.iterrows():
            G.add_edge(row['nameOrig'], row['nameDest'], weight=row['amount'], is_fraud=row['is_fraud'])
            
        pos = nx.spring_layout(G, k=0.30, seed=42)
        
        edge_legit_x, edge_legit_y = [], []
        edge_fraud_x, edge_fraud_y = [], []
        
        for edge in G.edges(data=True):
            u, v, data = edge
            x0, y0 = pos[u]
            x1, y1 = pos[v]
            if data.get('is_fraud', 0) == 1:
                edge_fraud_x.extend([x0, x1, None])
                edge_fraud_y.extend([y0, y1, None])
            else:
                edge_legit_x.extend([x0, x1, None])
                edge_legit_y.extend([y0, y1, None])
                
        edge_legit_trace = go.Scatter(
            x=edge_legit_x, y=edge_legit_y,
            line=dict(width=1, color='rgba(148, 163, 184, 0.3)'), # Slate-400 with opacity
            hoverinfo='none',
            mode='lines',
            name='Legit Transfer'
        )
        edge_fraud_trace = go.Scatter(
            x=edge_fraud_x, y=edge_fraud_y,
            line=dict(width=2.5, color='#EF4444'), # Bright red for fraud
            hoverinfo='none',
            mode='lines',
            name='Fraudulent Transfer'
        )
        
        node_hub_x, node_hub_y, node_hub_text = [], [], []
        node_fraud_x, node_fraud_y, node_fraud_text = [], [], []
        node_legit_x, node_legit_y, node_legit_text = [], [], []
        
        for node in G.nodes():
            x, y = pos[node]
            connections = len(list(G.neighbors(node)))
            
            if node in mule_list:
                node_hub_x.append(x)
                node_hub_y.append(y)
                node_hub_text.append(f"Account: {node}<br>Role: Mule Destination Hub<br>Connections: {connections}")
            else:
                is_fraud_node = any(G[node][nbr].get('is_fraud', 0) == 1 for nbr in G.neighbors(node))
                if is_fraud_node:
                    node_fraud_x.append(x)
                    node_fraud_y.append(y)
                    node_fraud_text.append(f"Account: {node}<br>Role: Suspect Customer (Fraud Sourced)<br>Connections: {connections}")
                else:
                    node_legit_x.append(x)
                    node_legit_y.append(y)
                    node_legit_text.append(f"Account: {node}<br>Role: Customer (Legit Sourced)<br>Connections: {connections}")
                    
        node_hub_trace = go.Scatter(
            x=node_hub_x, y=node_hub_y,
            mode='markers',
            hoverinfo='text',
            text=node_hub_text,
            marker=dict(showscale=False, color='#FB923C', size=20, symbol='diamond', line=dict(width=1, color='#FFFFFF')),
            name='Mule Destination Hub'
        )
        node_fraud_trace = go.Scatter(
            x=node_fraud_x, y=node_fraud_y,
            mode='markers',
            hoverinfo='text',
            text=node_fraud_text,
            marker=dict(showscale=False, color='#EF4444', size=14, symbol='circle', line=dict(width=1, color='#FFFFFF')),
            name='Suspect Customer (Fraud)'
        )
        node_legit_trace = go.Scatter(
            x=node_legit_x, y=node_legit_y,
            mode='markers',
            hoverinfo='text',
            text=node_legit_text,
            marker=dict(showscale=False, color='#38BDF8', size=10, symbol='circle', line=dict(width=1, color='#FFFFFF')),
            name='Customer (Legit)'
        )
        
        fig_net = go.Figure(
            data=[edge_legit_trace, edge_fraud_trace, node_legit_trace, node_fraud_trace, node_hub_trace],
            layout=go.Layout(
                title='Account Relationship Topology Graph (Mule Networks)',
                showlegend=True, hovermode='closest', margin=dict(b=0,l=0,r=0,t=40),
                paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                font_family='Outfit',
                legend=dict(
                    x=0.01,
                    y=0.99,
                    bgcolor='rgba(15, 23, 42, 0.8)',
                    bordercolor='rgba(255, 255, 255, 0.1)',
                    borderwidth=1,
                    font=dict(size=11, color='#FFFFFF')
                )
            )
        )
        st.plotly_chart(fig_net, use_container_width=True)
        
        # Display mule accounts table
        st.subheader("🚨 Identified Mule Destination Nodes")
        st.write("The following destination accounts are shared by multiple unique origin accounts, indicating structured money mules.")
        
        mule_query = """
            SELECT nameDest, COUNT(DISTINCT nameOrig) as customer_sharing_count, SUM(amount) as total_volume
            FROM transactions
            GROUP BY nameDest
            HAVING customer_sharing_count > 1
            ORDER BY customer_sharing_count DESC
            LIMIT 15
        """
        df_mule = pd.read_sql(mule_query, conn)
        st.dataframe(df_mule, use_container_width=True)
        
    # ------------------ TAB 5: CONTROL & RETRAIN ------------------
    with tab5:
        st.markdown('<h3 class="glow-text">⚙️ Control Panel & Retraining Configuration</h3>', unsafe_allow_html=True)
        
        col_ctrl1, col_ctrl2 = st.columns(2)
        with col_ctrl1:
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.markdown("##### 🚨 Mock Notification Configuration")
            st.write("Configure mock alerting parameters. High-risk transactions will trigger notifications.")
            
            m_sender = st.text_input("Sender Email Address", "alerts@finshield.com")
            m_recipient = st.text_input("Recipient Email Address", "fraud_team@finshield.com")
            m_pwd = st.text_input("Email App Password", "••••••••••••••••", type="password")
            
            if st.button("Save Alert Settings", use_container_width=True):
                os.environ["ALERT_SENDER_EMAIL"] = m_sender
                os.environ["ALERT_RECIPIENT_EMAIL"] = m_recipient
                if m_pwd != "••••••••••••••••":
                    os.environ["ALERT_EMAIL_PASSWORD"] = m_pwd
                st.success("Alert notification configuration saved locally!")
            st.markdown('</div>', unsafe_allow_html=True)
            
        with col_ctrl2:
            st.markdown('<div class="glass-card" style="height: 100%;">', unsafe_allow_html=True)
            st.markdown("##### 🧠 Adaptive Learning & Retraining")
            st.write("Enables the model to learn and adapt to new transactional behaviors. Retrains all 6 models using the updated SQLite database.")
            st.info("Triggering retraining re-runs feature scaling and updates all supervised and unsupervised models.")
            
            if st.button("🚀 Re-Run Pipeline & Retrain Models", use_container_width=True):
                with st.spinner("Retraining system..."):
                    from etl import run_etl
                    from models import train_and_evaluate_models
                    
                    run_etl('fraud_detection_excel')
                    train_and_evaluate_models()
                    
                    st.success("🎉 System retraining successful! Cache refreshed.")
                    st.cache_resource.clear()
                    st.rerun()
            st.markdown('</div>', unsafe_allow_html=True)

    # Close DB connection
    conn.close()
