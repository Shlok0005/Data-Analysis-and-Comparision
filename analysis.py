import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from pandas.plotting import autocorrelation_plot

st.set_page_config(layout="wide", page_title="Analytics Dashboard")
st.title("📊 Strategic Data Analysis Dashboard")


st.sidebar.header("⚙️ Configuration")
default_path = r"C:\Users\shlok\Downloads\Summary_2025-12-19.csv"
file_path = st.sidebar.text_input("Data Source Path", value=default_path)

@st.cache_data
def load_data(path):
    try:
        df = pd.read_csv(path)
        year_series = pd.to_numeric(df['Year'], errors='coerce')

        month_series = df['Month'].astype(str).str.split('.').str[0]

        mask_valid_year = year_series.notna()
        df = df[mask_valid_year].copy()
        

        df['Date'] = pd.to_datetime(
            year_series[mask_valid_year].astype(int).astype(str) + '-' + 
            month_series[mask_valid_year] + '-01',
            errors='coerce'
        )
        
        df = df.dropna(subset=['Date'])
        df = df.sort_values('Date')
        df.set_index('Date', inplace=True)

      
        for col in df.columns:
            if df[col].dtype == 'object':
                try:
                    cleaned = df[col].astype(str).str.replace(',', '').str.replace('$', '').str.replace(' ', '')
                    df[col] = pd.to_numeric(cleaned, errors='ignore')
                except:
                    pass
        return df
    except Exception as e:
        return str(e)

raw_df = load_data(file_path)

if isinstance(raw_df, str):
    st.error(f"Error loading file: {raw_df}")
    st.stop()


numeric_df = raw_df.select_dtypes(include=[np.number])
exclude_cols = ['Year', 'Month_Num', 'Month']
valid_metrics = [c for c in numeric_df.columns if c not in exclude_cols]

if not valid_metrics:
    st.error("No numeric metrics found to analyze.")
    st.stop()

target_metric = st.sidebar.selectbox("Select Metric to Analyze", valid_metrics, index=0)
raw_df[target_metric] = pd.to_numeric(raw_df[target_metric], errors='coerce').fillna(0)
df_monthly = raw_df[target_metric].resample('MS').sum().to_frame()
df_monthly['Year'] = df_monthly.index.year
df_monthly['Month'] = df_monthly.index.strftime('%b')
month_order = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
current_year = df_monthly.index.year.max()
last_year = current_year - 1
cur_val = df_monthly[df_monthly.index.year == current_year][target_metric].sum()
prev_val = df_monthly[df_monthly.index.year == last_year][target_metric].sum()
delta = ((cur_val - prev_val) / prev_val) * 100 if prev_val > 0 else 0
kpi1, kpi2, kpi3 = st.columns(3)
kpi1.metric(f"Total {target_metric} ({current_year})", f"{cur_val:,.0f}", f"{delta:.2f}% vs LY")
kpi2.metric(f"Average Monthly", f"{df_monthly[target_metric].mean():,.0f}")
kpi3.metric("Data Points", f"{len(raw_df)}")

tab1, tab2, tab3, tab4 = st.tabs([
    "📅 Monthly Comparison", 
    "📊 Quarterly Comparison", 
    "📈 Trend & Forecast", 
    "🔥 Heatmap Overview"
])

with tab1:
    st.subheader(f"Monthly Performance: Year over Year")
    
    # Session State for Select All / Clear All
    if 'selected_months' not in st.session_state:
        st.session_state.selected_months = month_order

    # Helper buttons
    col_btn1, col_btn2, col_dummy = st.columns([1, 1, 5])
    if col_btn1.button("Select All Months"):
        st.session_state.selected_months = month_order
    if col_btn2.button("Clear Months"):
        st.session_state.selected_months = []

    # Dropdown
    selected_months = st.multiselect(
        "Choose months to compare:", 
        month_order, 
        key='selected_months'
    )
    if selected_months:
        # Pivot Data
        monthly_pivot = df_monthly.pivot(index='Month', columns='Year', values=target_metric)
        monthly_pivot = monthly_pivot.reindex(month_order)
        filtered_pivot = monthly_pivot.loc[selected_months]
        
        # Plot
        fig, ax = plt.subplots(figsize=(10, 5))
        sns.lineplot(data=filtered_pivot, markers=True, linewidth=2.5, ax=ax)
        ax.set_title(f'{target_metric}: Monthly Comparison')
        ax.set_ylabel(target_metric)
        ax.grid(True, linestyle='--', alpha=0.6)
        st.pyplot(fig)
        
        with st.expander("Show Data Table"):
            st.dataframe(filtered_pivot.style.highlight_max(axis=1, color='lightgreen').format("{:,.0f}"))
    else:
        st.info("Please select at least one month.")


with tab2:
    st.subheader(f"Quarterly Performance")
    
 
    df_q = raw_df[target_metric].resample('Q').sum().to_frame()
    df_q['Year'] = df_q.index.year
    df_q['Quarter'] = df_q.index.to_series().dt.to_period('Q').astype(str).str[-2:]
    all_quarters = sorted(df_q['Quarter'].unique())

    
    if 'selected_quarters' not in st.session_state:
        st.session_state.selected_quarters = all_quarters

    col_btn_q1, col_btn_q2, col_dummy_q = st.columns([1, 1, 5])
    if col_btn_q1.button("Select All Quarters"):
        st.session_state.selected_quarters = all_quarters
    if col_btn_q2.button("Clear Quarters"):
        st.session_state.selected_quarters = []

    selected_qs = st.multiselect(
        "Choose quarters to compare:", 
        all_quarters, 
        key='selected_quarters'
    )
    
    if selected_qs:
        q_pivot = df_q.pivot(index='Quarter', columns='Year', values=target_metric)
        filtered_q_pivot = q_pivot.loc[selected_qs]
        
        fig, ax = plt.subplots(figsize=(10, 5))
        filtered_q_pivot.plot(kind='bar', width=0.8, ax=ax, edgecolor='black', alpha=0.8)
        ax.set_title(f'{target_metric}: Quarterly Comparison')
        ax.set_ylabel(target_metric)
        plt.xticks(rotation=0)
        ax.grid(axis='y', linestyle='--', alpha=0.6)
        st.pyplot(fig)
        
        with st.expander("Show Data Table"):
            st.dataframe(filtered_q_pivot.style.format("{:,.0f}"))
    else:
        st.info("Please select at least one quarter.")

with tab3:
    st.subheader("Trend Analysis & Forecast")
    
    series_clean = df_monthly[target_metric].interpolate(method='linear')
    
    col1, col2 = st.columns([3, 1])
    
    with col1:
        try:
           
            model = ExponentialSmoothing(
                series_clean, 
                seasonal='add', 
                seasonal_periods=12,
                trend='add', 
                damped_trend=True
            ).fit()
            
            forecast = model.forecast(6)
            
            plt.figure(figsize=(10, 5))
            plt.plot(series_clean.index, series_clean, label='Actual Data', marker='o')
            plt.plot(forecast.index, forecast, label='6-Month Forecast', color='red', linestyle='--', marker='x')
            plt.title(f"Trend & Forecast: {target_metric}")
            plt.legend()
            plt.grid(True, alpha=0.3)
            st.pyplot(plt)
        except Exception as e:
            st.warning("Not enough data for advanced forecasting. Showing simple trend.")
            st.line_chart(series_clean)

    with col2:
        st.markdown("**Periodicity (Seasonality Check)**")
        fig_auto, ax_auto = plt.subplots(figsize=(4, 4))
        autocorrelation_plot(df_monthly[target_metric], ax=ax_auto)
        ax_auto.set_title("Autocorrelation")
        # remove labels to make it cleaner for side view
        ax_auto.set_xlabel("Lag")
        ax_auto.set_ylabel("")
        st.pyplot(fig_auto)
        st.caption("Peaks indicate repeating cycles.")


with tab4:
    st.subheader("Seasonal Heatmap")
    
    pivot_heat = df_monthly.pivot_table(index='Month', columns='Year', values=target_metric, aggfunc='sum')
    pivot_heat = pivot_heat.reindex(month_order)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(pivot_heat, annot=True, fmt=",.0f", cmap="YlGnBu", linewidths=.5, ax=ax)
    ax.set_title(f"Intensity Matrix: {target_metric}")
    st.pyplot(fig)