import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(page_title="Credit Risk Portfolio Monitor", layout="wide")

@st.cache_data
def load_data():
    df = pd.read_csv('portfolio_data.csv')
    metrics = pd.read_csv('model_metrics.csv').iloc[0]
    return df, metrics

try:
    df, metrics = load_data()
except FileNotFoundError:
    st.error("Please run 'python model_pipeline.py' first.")
    st.stop()

st.title("🏦 Credit Risk Scoring & Data Drift Monitor")
st.markdown("Ongoing tracking of PD Scorecard performance and Next-Quarter Macroeconomic Data Drift.")
st.markdown("---")

# Key Performance Indicators (Targets Removed)
st.subheader("⚙️ Base Model Performance & Next Quarter Drift")
col1, col2, col3, col4 = st.columns(4)

col1.metric("AUC-ROC", f"{metrics['AUC']:.2f}")
col2.metric("Gini Coefficient", f"{metrics['Gini']:.2f}")
col3.metric("KS-Statistic", f"{metrics['KS']:.1f}")

# Keeping the dynamic PSI status since the drift is actively simulated in the script
psi = metrics['PSI']
if psi < 0.1:
    psi_status = "🟢 Stable"
elif psi < 0.25:
    psi_status = "🟡 Slight Drift"
else:
    psi_status = "🔴 Major Drift Detected"
col4.metric("PSI (Data Drift Index)", f"{psi:.3f}", psi_status, delta_color="inverse")

st.markdown("---")

col_left, col_right = st.columns(2)

with col_left:
    st.subheader("🔄 Risk Migration (Current vs. Next Quarter)")
    st.markdown("Tracking account risk downgrades due to forecasted macroeconomic stress.")
    
    # Create Transition Matrix
    migration_matrix = pd.crosstab(df['Current_Grade'], df['Next_Q_Grade'], normalize='index') * 100
    
    # BUG FIX: Force the matrix to always be 5x5 (A-E), even if a grade has 0 accounts
    grades = ['A', 'B', 'C', 'D', 'E']
    migration_matrix = migration_matrix.reindex(index=grades, columns=grades, fill_value=0)
    
    fig_heatmap = px.imshow(
        migration_matrix.round(1),
        text_auto=True, 
        color_continuous_scale='Blues',
        labels=dict(x="Next Quarter Grade", y="Current Grade", color="% of Accounts"),
        x=grades,
        y=grades
    )
    st.plotly_chart(fig_heatmap, use_container_width=True)

with col_right:
    st.subheader("📊 Portfolio Segment Risk Shifts")
    st.markdown("Average Probability of Default (PD) by Loan Purpose.")
    
    segment_data = df.groupby('purpose').agg(
        Current_PD=('pd_score', 'mean'),
        Next_Q_PD=('Next_Q_Score', 'mean')
    ).reset_index().head(10) # Top 10 purposes
    
    segment_data['Current_PD'] = segment_data['Current_PD'] * 100
    segment_data['Next_Q_PD'] = segment_data['Next_Q_PD'] * 100
    
    fig_bar = go.Figure(data=[
        go.Bar(name='Current Quarter PD (%)', x=segment_data['purpose'], y=segment_data['Current_PD'], marker_color='lightblue'),
        go.Bar(name='Next Quarter Stressed PD (%)', x=segment_data['purpose'], y=segment_data['Next_Q_PD'], marker_color='salmon')
    ])
    fig_bar.update_layout(barmode='group', xaxis_tickangle=-45)
    st.plotly_chart(fig_bar, use_container_width=True)

st.markdown("---")
st.subheader("⚠️ Severe Risk Downgrades (Dropped from Good/Fair to High Risk)")
st.markdown("Accounts that originated in Grades A, B, or C, but have drifted into D or E due to economic stress.")

# Filter for accounts that dropped significantly
severe_downgrades = df[
    (df['Current_Grade'].isin(['A', 'B', 'C'])) & 
    (df['Next_Q_Grade'].isin(['D', 'E']))
].head(50)

severe_downgrades['Current PD'] = severe_downgrades['pd_score'].apply(lambda x: f"{x:.2%}")
severe_downgrades['Next Qtr PD'] = severe_downgrades['Next_Q_Score'].apply(lambda x: f"{x:.2%}")

st.dataframe(severe_downgrades[['purpose', 'Current_Grade', 'Next_Q_Grade', 'Current PD', 'Next Qtr PD']])