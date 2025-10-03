import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from io import StringIO

# --- 1. DATA CLEANING AND PREPARATION FUNCTION ---

def clean_and_aggregate_data(df):
    """
    Performs data cleaning, transformation, and statistical aggregation
    on the raw DataFrame.
    """
    # 1. Clean Column Names
    # Strip leading/trailing whitespaces and replace spaces with underscores
    df.columns = df.columns.str.strip().str.replace(' ', '_')

    # 2. Drop empty/unnecessary columns based on previous inspection
    columns_to_drop = ['Unnamed:_49', 'Unnamed:_50']
    df = df.drop(columns=[col for col in columns_to_drop if col in df.columns], errors='ignore')

    # 3. Date Conversion
    # Convert 'Creation Date' to datetime objects and extract month/year
    df['Creation_Date'] = pd.to_datetime(df['Creation_Date'], errors='coerce', utc=True)
    # Filter out NaT values resulting from coercion errors
    df = df.dropna(subset=['Creation_Date'])
    
    df['Month_Year'] = df['Creation_Date'].dt.to_period('M').astype(str)

    # 4. Expected Budget Cleaning (Standardize to a numeric value)
    def clean_budget(budget):
        if pd.isna(budget):
            return np.nan
        
        budget = str(budget).replace(',', '').upper()
        
        # Convert 'Lac' units to a standard value (e.g., 100000)
        if 'LAC' in budget:
            val = budget.replace('LACS', '').replace('LAC', '').strip()
            try:
                return float(val) * 100000
            except ValueError:
                return np.nan
        # Convert 'K' units to a standard value (e.g., 1000)
        elif 'K' in budget:
            val = budget.replace('K', '').strip()
            try:
                return float(val) * 1000
            except ValueError:
                return np.nan
        else:
            try:
                return float(budget)
            except ValueError:
                return np.nan

    df['Cleaned_Exp_Budget'] = df['Exp_Budget'].apply(clean_budget)
    
    # --- 5. STATISTICAL AGGREGATIONS ---
    
    results = {}
    
    # 5.1. Lead Volume Over Time (Monthly Trend)
    results['monthly'] = df.groupby('Month_Year').size().reset_index(name='Total_Leads')
    results['monthly'].sort_values(by='Month_Year', inplace=True)
    
    # 5.2. Lead Source Performance (Top 10 Campaigns)
    results['source'] = df.groupby(['SOL', 'Campaign_Name']).size().reset_index(name='Total_Leads')
    results['source'] = results['source'].groupby('Campaign_Name')['Total_Leads'].sum().nlargest(10).reset_index()

    # 5.3. Lead Status Breakdown (Sales Funnel)
    results['status'] = df.groupby('Status').size().reset_index(name='Total_Leads')
    
    # 5.4. Geographic Analysis (Top States)
    results['state'] = df.groupby('State').size().reset_index(name='Total_Leads')
    results['state'].sort_values(by='Total_Leads', ascending=False, inplace=True)
    results['state'] = results['state'].head(20)

    # 5.5. Budget Analysis (KPIs)
    results['kpi_data'] = df['Cleaned_Exp_Budget'].agg(['count', 'mean', 'median', 'std', 'min', 'max']).to_dict()

    # 5.6. Team/Agent Performance (Top Agents by Lead Volume)
    results['agent'] = df.groupby('Agent_Name').size().reset_index(name='Total_Leads')
    results['agent'].sort_values(by='Total_Leads', ascending=False, inplace=True)
    results['agent'] = results['agent'].head(10)

    # 5.7. Overall Total
    results['total_leads'] = results['monthly']['Total_Leads'].sum()

    return results

# --- 2. DASHBOARD RENDERING FUNCTION ---

def render_dashboard(data):
    """Renders the Streamlit dashboard using the aggregated data."""
    st.title("📊 Lead Sheet 2025: Interactive Statistical Dashboard")
    st.markdown("---")

    df_monthly = data['monthly']
    df_source = data['source']
    df_status = data['status']
    df_state = data['state']
    kpi_data = data['kpi_data']
    df_agent = data['agent']
    total_leads = data['total_leads']

    # --- 2.1. KPI SECTION (Key Performance Indicators) ---
    st.header("1. Expected Budget & Total Leads")

    mean_budget = kpi_data.get('mean', 0)
    median_budget = kpi_data.get('median', 0)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(label="Total Leads", value=f"{total_leads:,}")

    with col2:
        st.metric(label="Average Exp. Budget (INR)", value=f"₹ {mean_budget:,.0f}")
        st.caption("Average Expected Budget after cleaning.")

    with col3:
        st.metric(label="Median Exp. Budget (INR)", value=f"₹ {median_budget:,.0f}")
        st.caption("Median is less affected by outliers.")

    st.markdown("---")

    # --- 2.2. LEAD VOLUME TREND ---
    st.header("2. Lead Volume Trend")
    fig_trend = px.line(
        df_monthly,
        x='Month_Year',
        y='Total_Leads',
        title="Monthly Lead Generation Trend",
        markers=True,
        labels={'Month_Year': 'Month', 'Total_Leads': 'Total Leads'},
        color_discrete_sequence=px.colors.qualitative.Plotly
    )
    fig_trend.update_layout(xaxis_tickangle=-45)
    st.plotly_chart(fig_trend, use_container_width=True)

    st.markdown("---")

    # --- 2.3. FUNNEL AND SOURCE ANALYSIS ---
    st.header("3. Sales Funnel and Source Performance")

    col_status, col_source = st.columns(2)

    with col_status:
        st.subheader("Lead Status Breakdown")
        fig_status = px.pie(
            df_status,
            names='Status',
            values='Total_Leads',
            title='Distribution by Lead Status',
            hole=0.3,
            color_discrete_sequence=px.colors.sequential.Agsunset
        )
        st.plotly_chart(fig_status, use_container_width=True)

    with col_source:
        st.subheader("Top 10 Campaigns by Volume")
        fig_source_bar = px.bar(
            df_source,
            x='Total_Leads',
            y='Campaign_Name',
            orientation='h',
            color='Total_Leads',
            title='Lead Volume by Top Campaigns',
            labels={'Total_Leads': 'Total Leads', 'Campaign_Name': 'Campaign Name'},
            color_continuous_scale=px.colors.sequential.Viridis
        )
        fig_source_bar.update_layout(yaxis={'categoryorder':'total ascending'})
        st.plotly_chart(fig_source_bar, use_container_width=True)

    st.markdown("---")

    # --- 2.4. GEOGRAPHIC AND TEAM ANALYSIS ---
    st.header("4. Geographic and Agent Analysis")

    col_state, col_agent = st.columns(2)

    with col_state:
        st.subheader("Top 20 States by Lead Volume")
        fig_state = px.bar(
            df_state,
            x='Total_Leads',
            y='State',
            orientation='h',
            color='Total_Leads',
            title='Leads by State',
            labels={'Total_Leads': 'Total Leads', 'State': 'State'},
            color_continuous_scale=px.colors.sequential.Plasma
        )
        fig_state.update_layout(yaxis={'categoryorder':'total ascending'})
        st.plotly_chart(fig_state, use_container_width=True)

    with col_agent:
        st.subheader("Top 10 Agents by Lead Volume")
        fig_agent = px.bar(
            df_agent,
            x='Total_Leads',
            y='Agent_Name',
            orientation='h',
            color='Total_Leads',
            title='Leads Handled by Agent',
            labels={'Total_Leads': 'Total Leads', 'Agent_Name': 'Agent Name'},
            color_continuous_scale=px.colors.sequential.Cividis
        )
        fig_agent.update_layout(yaxis={'categoryorder':'total ascending'})
        st.plotly_chart(fig_agent, use_container_width=True)

    st.markdown("---")
    st.caption("Analysis powered by Streamlit and Plotly.")

# --- 3. STREAMLIT APP ENTRY POINT ---

def app():
    st.set_page_config(
        page_title="Lead Analysis Dashboard",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    # File Uploader in the sidebar
    st.sidebar.title("Upload CSV File")
    uploaded_file = st.sidebar.file_uploader(
        "Upload your Lead Sheet CSV here", 
        type=["csv"],
        help="Please upload the file with the columns from your 'LEAD SHEET 2025 - Lead.csv'."
    )

    if uploaded_file is not None:
        # Read the uploaded file into a DataFrame
        try:
            # Use StringIO for text file processing
            stringio = StringIO(uploaded_file.getvalue().decode("utf-8"))
            raw_df = pd.read_csv(stringio)
            
            st.sidebar.success("File uploaded successfully!")
            
            with st.spinner('Analyzing data and building dashboard...'):
                # 1. Clean and Aggregate Data
                aggregated_data = clean_and_aggregate_data(raw_df.copy())
                
                # 2. Render Dashboard
                render_dashboard(aggregated_data)
                
        except Exception as e:
            st.error(f"An error occurred during file processing or analysis: {e}")
            st.info("Please ensure your CSV file is correctly formatted and contains the expected columns.")
            
    else:
        st.title("Welcome to the Lead Sheet Analytics Dashboard")
        st.info("Please upload your 'LEAD SHEET 2025 - Lead.csv' file in the sidebar to generate the dynamic dashboard.")
        st.markdown("""
        ### Dashboard Overview:
        * **KPIs:** Total leads and key budget statistics.
        * **Trend:** Monthly lead generation volume.
        * **Funnel:** Breakdown of leads by 'Status'.
        * **Performance:** Top campaigns and agent lead volume.
        * **Geographic:** Top states contributing to lead volume.
        """)

if __name__ == "__main__":
    app()
