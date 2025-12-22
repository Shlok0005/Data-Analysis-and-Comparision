import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.holtwinters import ExponentialSmoothing

# --- PAGE CONFIGURATION ---
st.set_page_config(layout="wide", page_title="Interactive Analytics Dashboard")
st.title("📊 Strategic Data Analysis (Interactive Edition)")

st.sidebar.header("⚙️ Data Configuration")

default_actual = r"C:\Users\shlok\Downloads\Summary_2025-12-19.csv"
actual_path = st.sidebar.text_input("📂 Actual Data Path", value=default_actual)

default_forecast = r"C:\Users\shlok\Downloads\forecast_2025-12-19.csv"
forecast_path = st.sidebar.text_input("📂 Forecast Data Path", value=default_forecast)

@st.cache_data
def load_data(path):
    if not path: return None
    try:
        df = pd.read_csv(path)
        # Robust Date Creation
        year_series = pd.to_numeric(df['Year'], errors='coerce')
        month_series = df['Month'].astype(str).str.split('.').str[0]
        mask_valid_year = year_series.notna()
        df = df[mask_valid_year].copy()
        
        df['Date'] = pd.to_datetime(
            year_series[mask_valid_year].astype(int).astype(str) + '-' + 
            month_series[mask_valid_year] + '-01', errors='coerce'
        )
        df = df.dropna(subset=['Date']).sort_values('Date').set_index('Date')
        
        # Clean Numeric Columns
        for col in df.columns:
            if df[col].dtype == 'object':
                try:
                    cleaned = df[col].astype(str).str.replace(',', '').str.replace('$', '').str.replace(' ', '')
                    df[col] = pd.to_numeric(cleaned, errors='ignore')
                except: pass
        return df
    except Exception as e:
        return str(e)

df_actual = load_data(actual_path)
df_forecast = load_data(forecast_path)

if isinstance(df_actual, str) or df_actual is None:
    st.error(f"Error loading Actual Data: {df_actual}")
    st.stop()

# Metric Selection
numeric_cols = df_actual.select_dtypes(include=[np.number]).columns
valid_metrics = [c for c in numeric_cols if c not in ['Year', 'Month_Num']]
target_metric = st.sidebar.selectbox("Select Metric", valid_metrics, index=0)

# Resample Actuals
df_actual[target_metric] = pd.to_numeric(df_actual[target_metric], errors='coerce').fillna(0)
df_monthly = df_actual[target_metric].resample('MS').sum().to_frame()
df_monthly['Year'] = df_monthly.index.year
df_monthly['Month'] = df_monthly.index.strftime('%b')
month_order = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']

# Resample Forecast
df_monthly_forecast = None
if isinstance(df_forecast, pd.DataFrame) and target_metric in df_forecast.columns:
    df_forecast[target_metric] = pd.to_numeric(df_forecast[target_metric], errors='coerce').fillna(0)
    df_monthly_forecast = df_forecast[target_metric].resample('MS').sum().to_frame()
    df_monthly_forecast['Month'] = df_monthly_forecast.index.strftime('%b')
    df_monthly_forecast['Year'] = df_monthly_forecast.index.year


current_year = df_monthly.index.year.max()
cur_val = df_monthly[df_monthly.index.year == current_year][target_metric].sum()
prev_val = df_monthly[df_monthly.index.year == (current_year - 1)][target_metric].sum()
delta = ((cur_val - prev_val) / prev_val) * 100 if prev_val > 0 else 0

c1, c2, c3 = st.columns(3)
c1.metric(f"Total {current_year}", f"{cur_val:,.0f}", f"{delta:.1f}%")
c2.metric("Avg Monthly", f"{df_monthly[target_metric].mean():,.0f}")
c3.metric("Dataset Size", f"{len(df_actual)} Months")


t1, t2, t3, t4, t5 = st.tabs(["⚔️ Forecast Audit", "📅 Monthly Interactive", "📊 Quarterly", "🔥 Heatmap", "🧩 Segment Breakdown"])

# --- TAB 1: FORECAST AUDIT (PLOTLY) ---
with t1:
    st.subheader("Actuals vs Forecast: Seasonality Audit")
    
    if df_monthly_forecast is not None:
        # 1. AUTOMATIC CHECK LOGIC
        st.markdown("##### 🤖 Automated Seasonality Check")
        
        # Calculate Average for Strategic Months vs Rest in FORECAST
        strategic_months = ['Mar', 'Apr', 'Dec']
        fc_strategic = df_monthly_forecast[df_monthly_forecast['Month'].isin(strategic_months)][target_metric].mean()
        fc_rest = df_monthly_forecast[~df_monthly_forecast['Month'].isin(strategic_months)][target_metric].mean()
        
        col_check1, col_check2 = st.columns([3, 1])
        with col_check1:
            if fc_strategic > fc_rest:
                st.success(f"✅ **PASS:** The Forecast generally respects your seasonality. Average of Mar/Apr/Dec ({fc_strategic:,.0f}) is HIGHER than other months ({fc_rest:,.0f}).")
            else:
                st.error(f"⚠️ **FAIL:** The Forecast does NOT match your seasonality observations. Mar/Apr/Dec average ({fc_strategic:,.0f}) is LOWER than the rest of the year ({fc_rest:,.0f}).")
        
        # 2. INTERACTIVE TIMELINE
        fig_time = go.Figure()
        fig_time.add_trace(go.Scatter(x=df_monthly.index, y=df_monthly[target_metric], mode='lines+markers', name='Actuals', line=dict(color='blue')))
        fig_time.add_trace(go.Scatter(x=df_monthly_forecast.index, y=df_monthly_forecast[target_metric], mode='lines+markers', name='Forecast', line=dict(color='orange', dash='dash')))
        fig_time.update_layout(title="Timeline Comparison (Zoom In Enabled)", xaxis_title="Date", yaxis_title=target_metric, hovermode="x unified")
        st.plotly_chart(fig_time, use_container_width=True)
        
        # 3. SEASONAL PROFILE COMPARISON
        st.markdown("##### 🍂 Seasonal Shape Comparison")
        # Aggregation
        prof_act = df_monthly.groupby('Month')[target_metric].mean().reindex(month_order)
        prof_for = df_monthly_forecast.groupby('Month')[target_metric].mean().reindex(month_order)
        
        fig_prof = go.Figure()
        fig_prof.add_trace(go.Scatter(x=prof_act.index, y=prof_act, name='Actual Pattern', line=dict(color='blue')))
        fig_prof.add_trace(go.Scatter(x=prof_for.index, y=prof_for, name='Forecast Pattern', line=dict(color='orange', dash='dot')))
        
        # Add Highlight Bands for Mar, Apr, Dec
        max_y = max(prof_act.max(), prof_for.max())
        for m in strategic_months:
            fig_prof.add_vrect(x0=month_order.index(m)-0.4, x1=month_order.index(m)+0.4, 
                               fillcolor="yellow", opacity=0.2, layer="below", line_width=0,
                               annotation_text=m, annotation_position="top left")
            
        fig_prof.update_layout(title="Average Monthly Pattern (Yellow = Your Observed Seasonality)", xaxis_title="Month")
        st.plotly_chart(fig_prof, use_container_width=True)

    else:
        st.warning("Please load a valid Forecast file to perform the Audit.")

# --- TAB 2: MONTHLY INTERACTIVE ---
with t2:
    st.subheader("Monthly Performance with Segmentation")
    st.caption("Filter by specific segments. Future years (from Forecast) will appear in the Year selector if available.")

    # 1. IDENTIFY CATEGORIES & CREATE FILTERS
    potential_cats = [c for c in df_actual.columns if df_actual[c].dtype == 'object' and c not in ['Month', 'Year', 'Date']]
    
    current_df = df_actual.copy()
    current_forecast = df_forecast.copy() if isinstance(df_forecast, pd.DataFrame) else None
    
    if potential_cats:
        st.markdown("###### 🌪️ Filter Segments")
        cols_filter = st.columns(len(potential_cats))
        
        for i, col in enumerate(potential_cats):
            with cols_filter[i]:
                options = sorted(df_actual[col].astype(str).unique())
                key_ss = f"filter_{col}"
                if key_ss not in st.session_state:
                    st.session_state[key_ss] = options
                
                # Select All / Clear Buttons
                fb1, fb2 = st.columns(2)
                if fb1.button(f"All", key=f"all_{col}"):
                    st.session_state[key_ss] = options
                    st.rerun()
                if fb2.button(f"Clear", key=f"clear_{col}"):
                    st.session_state[key_ss] = []
                    st.rerun()
                
                selected = st.multiselect(col, options, key=key_ss)
                
                # Filter Actuals Only
                current_df = current_df[current_df[col].isin(selected)]
    
    # 2. RE-AGGREGATE BASED ON FILTERS
    # Actuals
    current_df[target_metric] = pd.to_numeric(current_df[target_metric], errors='coerce').fillna(0)
    df_mon_filtered = current_df[target_metric].resample('MS').sum().to_frame()
    df_mon_filtered['Year'] = df_mon_filtered.index.year
    df_mon_filtered['Month'] = df_mon_filtered.index.strftime('%b')
    
    # Forecast (Total)
    df_fc_filtered = None
    if current_forecast is not None:
        current_forecast[target_metric] = pd.to_numeric(current_forecast[target_metric], errors='coerce').fillna(0)
        df_fc_filtered = current_forecast[target_metric].resample('MS').sum().to_frame()
        df_fc_filtered['Year'] = df_fc_filtered.index.year
        df_fc_filtered['Month'] = df_fc_filtered.index.strftime('%b')

    st.divider()
    
    # 3. MERGE ACTUALS AND FORECAST (PRIORITIZING ACTUALS)
    # We want to create a unified dataset where '2026' etc from forecast appears as just another year.
    # Logic: Take Actuals. Then take Forecast rows where the Date does NOT exist in Actuals.
    
    df_combined = df_mon_filtered.copy()
    
    if df_fc_filtered is not None:
        # Find dates in Forecast that are NOT in Actuals
        new_dates = df_fc_filtered.index.difference(df_mon_filtered.index)
        
        if not new_dates.empty:
            df_to_add = df_fc_filtered.loc[new_dates].copy()
            df_combined = pd.concat([df_combined, df_to_add]).sort_index()

    # 4. YEAR SELECTION & PLOTTING
    all_years = sorted(df_combined['Year'].unique())
    if 'sel_years' not in st.session_state: st.session_state.sel_years = all_years
    
    col_y1, col_y2, col_y3 = st.columns([1, 1, 4])
    if col_y1.button("Select All Years"): 
        st.session_state.sel_years = all_years
        st.rerun()
    if col_y2.button("Clear Years"): 
        st.session_state.sel_years = []
        st.rerun()
        
    selected_years = st.multiselect("Select Years to Compare", all_years, key='sel_years')
    
    if selected_years:
        # Filter combined dataset by selected years
        df_subset = df_combined[df_combined['Year'].isin(selected_years)]
        
        # Pivot
        pivot_mon = df_subset.pivot(index='Month', columns='Year', values=target_metric).reindex(month_order)
        pivot_mon.columns = pivot_mon.columns.astype(str)
            
        # Plot
        fig_mon = px.line(pivot_mon, x=pivot_mon.index, y=pivot_mon.columns, markers=True, 
                          title=f"Year-over-Year Comparison: {target_metric}", 
                          labels={"value": target_metric, "Month": "Month", "variable": "Year"})
        
        st.plotly_chart(fig_mon, use_container_width=True)
    else:
        st.info("Select at least one year to view the graph.")

# --- TAB 3: QUARTERLY ---
with t3:
    df_q = df_actual[target_metric].resample('Q').sum().to_frame()
    df_q['Year'] = df_q.index.year
    df_q['Quarter'] = df_q.index.to_series().dt.to_period('Q').astype(str).str[-2:]
    
    fig_q = px.bar(df_q, x='Quarter', y=target_metric, color='Year', barmode='group', 
                   title="Quarterly Performance Grouped by Year")
    st.plotly_chart(fig_q, use_container_width=True)

# --- TAB 4: HEATMAP (PLOTLY STYLE) ---
with t4:
    pivot_heat = df_monthly.pivot_table(index='Month', columns='Year', values=target_metric, aggfunc='sum').reindex(month_order)
    
    fig_heat = px.imshow(pivot_heat, text_auto=".2s", aspect="auto", color_continuous_scale="Blues",
                         title=f"Heatmap: {target_metric} Intensity")
    st.plotly_chart(fig_heat, use_container_width=True)

# --- TAB 5: SEGMENT BREAKDOWN (NEW) ---
with t5:
    st.subheader(f"Deep Dive: {target_metric} by Segments")
    st.caption("Classify metrics by Role, Employment Type, etc., and map them against one another.")
    
    # Identify Categorical Columns (excluding time-related ones)
    potential_cats = [c for c in df_actual.columns if df_actual[c].dtype == 'object' and c not in ['Month', 'Year', 'Date']]
    
    if not potential_cats:
        st.warning("No categorical columns (like 'Role Segment' or 'EmploymentType') found in your data.")
    else:
        col_sel1, col_sel2 = st.columns(2)
        
        # Smart Defaults: Try to find 'Role Segment' and 'EmploymentType' if they exist
        idx_1 = next((i for i, c in enumerate(potential_cats) if 'Role' in c or 'Segment' in c), 0)
        idx_2 = next((i for i, c in enumerate(potential_cats) if 'Employment' in c or 'Type' in c), 1 if len(potential_cats) > 1 else 0)
        
        dim1 = col_sel1.selectbox("Primary Dimension (Color in Graph)", potential_cats, index=idx_1)
        dim2 = col_sel2.selectbox("Secondary Dimension (Cross-Map)", potential_cats, index=idx_2)
        
        st.divider()

        # 1. EVOLUTION GRAPH (Time Series Stacked)
        st.markdown(f"##### 1. Evolution of {target_metric} by **{dim1}**")
        
        # Aggregate data by Month and Selected Dimension
        df_seg_time = df_actual.groupby([pd.Grouper(freq='MS'), dim1])[target_metric].sum().reset_index()
        
        fig_seg_time = px.bar(df_seg_time, x='Date', y=target_metric, color=dim1,
                              title=f"Monthly {target_metric} Stacked by {dim1}",
                              barmode='stack', # This stacks them on top of each other
                              hover_data=[dim1, target_metric])
        st.plotly_chart(fig_seg_time, use_container_width=True)
        
        st.divider()

        # 2. CROSS-MAPPING MATRIX (Heatmap)
        st.markdown(f"##### 2. Mapping: **{dim1}** vs **{dim2}**")
        st.markdown(f"This matrix shows the total `{target_metric}` for every combination of {dim1} and {dim2}.")
        
        # Pivot table for Dim1 vs Dim2
        pivot_seg = df_actual.pivot_table(index=dim1, columns=dim2, values=target_metric, aggfunc='sum').fillna(0)
        
        fig_matrix = px.imshow(pivot_seg, text_auto=".2s", aspect="auto", 
                               color_continuous_scale="Viridis",
                               labels=dict(x=dim2, y=dim1, color=target_metric),
                               title=f"Intersection Matrix: {dim1} vs {dim2}")
        st.plotly_chart(fig_matrix, use_container_width=True)