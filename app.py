import streamlit as st
import pandas as pd
import numpy as np
import wbgapi as wb
import sdmx
import plotly.express as px
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error

st.set_page_config(page_title="Macroeconomic Dashboard", page_icon="📈", layout="wide")

st.title("Phân Tích & Dự Báo Kinh Tế Vĩ Mô 📈")

# Sidebar
st.sidebar.header("Tùy Chọn Cấu Hình")
data_source = st.sidebar.radio("Nguồn Dữ Liệu", ("World Bank (WB)", "Quỹ Tiền Tệ Quốc Tế (IMF)"))
st.markdown(f"**Đang hiển thị dữ liệu từ:** {data_source}")

countries = {'VNM': 'Việt Nam', 'CHN': 'Trung Quốc', 'LAO': 'Lào', 'THA': 'Thái Lan', 'SGP': 'Singapore'}
selected_country_code = st.sidebar.selectbox("Quốc gia", options=list(countries.keys()), format_func=lambda x: countries[x], index=0)

start_year = st.sidebar.slider("Năm bắt đầu", 2000, 2028, 2010)
end_year = st.sidebar.slider("Năm kết thúc", 2000, 2028, 2024)

# Data Fetching
@st.cache_data
def load_wb_data(country_code, start, end):
    indicators = {
        'NY.GDP.MKTP.KD.ZG': 'GDP',
        'FM.LBL.BMNY.GD.ZS': 'M2',
        'FP.CPI.TOTL.ZG': 'INF',
        'FR.INR.RINR': 'R',
        'NE.TRD.GNFS.ZS': 'TRADE'
    }
    try:
        df = wb.data.DataFrame(list(indicators.keys()), [country_code], range(start, end+1))
        df = df.T
        df.index = df.index.str.replace('YR', '').astype(int)
        df.index.name = 'year'
        df.columns = [indicators.get(c, c) for c in df.columns]
        df.sort_index(inplace=True)
        df = df.fillna(df.mean())
        return df
    except Exception as e:
        st.error(f"Lỗi khi tải dữ liệu World Bank: {e}")
        return pd.DataFrame()

@st.cache_data
def load_imf_data(country_code, start, end):
    try:
        IMF_DATA = sdmx.Client('IMF_DATA')
        # NGDPD
        msg_weo = IMF_DATA.data('WEO', key=f'{country_code}.NGDPD.A', params={'startPeriod': start, 'endPeriod': end})
        df_weo = sdmx.to_pandas(msg_weo)
        if isinstance(df_weo, pd.Series):
            df_weo = df_weo.to_frame()
        if 'TIME_PERIOD' in df_weo.index.names:
            df_weo = df_weo.reset_index(level=[n for n in df_weo.index.names if n != 'TIME_PERIOD'], drop=True)
        df_weo.columns = ['NGDPD']
        
        # R_F
        msg_bop = IMF_DATA.data('BOP', key=f'{country_code}.A_T.R_F.USD.A', params={'startPeriod': start, 'endPeriod': end})
        df_rf = sdmx.to_pandas(msg_bop)
        if isinstance(df_rf, pd.Series):
            df_rf = df_rf.to_frame()
        if 'TIME_PERIOD' in df_rf.index.names:
            df_rf = df_rf.reset_index(level=[n for n in df_rf.index.names if n != 'TIME_PERIOD'], drop=True)
        df_rf.columns = ['R_F']
        
        # R_FR2
        msg_bop2 = IMF_DATA.data('BOP', key=f'{country_code}.A_T.R_FR2.USD.A', params={'startPeriod': start, 'endPeriod': end})
        df_rf2 = sdmx.to_pandas(msg_bop2)
        if isinstance(df_rf2, pd.Series):
            df_rf2 = df_rf2.to_frame()
        if 'TIME_PERIOD' in df_rf2.index.names:
            df_rf2 = df_rf2.reset_index(level=[n for n in df_rf2.index.names if n != 'TIME_PERIOD'], drop=True)
        df_rf2.columns = ['R_FR2']
        
        df_imf = pd.concat([df_weo, df_rf, df_rf2], axis=1)
        df_imf.index = df_imf.index.astype(int)
        df_imf.index.name = 'year'
        df_imf = df_imf.sort_index()
        return df_imf
    except Exception as e:
        st.error(f"Lỗi khi truy xuất cấu trúc SDMX từ IMF: {e}")
        return pd.DataFrame()

if data_source == "World Bank (WB)":
    df = load_wb_data(selected_country_code, start_year, end_year)
else:
    df = load_imf_data(selected_country_code, start_year, end_year)

if df is None or df.empty:
    st.warning("Không có đủ dữ liệu cho các tiêu chí vừa chọn để vẽ biểu đồ.")
    st.stop()

# TABS LAYOUT
if data_source == "World Bank (WB)":
    tab1, tab2, tab3 = st.tabs(["Tổng quan Dữ liệu", "Trực quan hóa (Plotly)", "Dự báo (Prediction)"])

    with tab1:
        st.subheader(f"Dữ liệu thô - {countries.get(selected_country_code, selected_country_code)}")
        st.dataframe(df.style.highlight_max(axis=0))
        st.subheader("Thống kê Mô tả")
        st.dataframe(df.describe())

    with tab2:
        st.subheader("Biểu đồ Xu hướng Vĩ mô")
        fig_line = px.line(df.reset_index(), x='year', y=['GDP', 'INF', 'R'], 
                           title="Xu hướng GDP, Lạm phát (INF) và Lãi suất (R)",
                           labels={'value': 'Tỷ lệ (%)', 'year': 'Năm', 'variable': 'Chỉ số'})
        st.plotly_chart(fig_line, use_container_width=True)
        
        fig_scatter = px.scatter(df, x='M2', y='GDP', size='TRADE', color='INF',
                                 title="Tương quan giữa Tăng trưởng (GDP), Tiền cơ sở (M2) & Thương mại",
                                 labels={'M2': 'M2 (% GDP)', 'GDP': 'Tăng trưởng GDP (%)'})
        st.plotly_chart(fig_scatter, use_container_width=True)

    with tab3:
        st.subheader("Dự báo Tăng trưởng GDP")
        st.markdown("Mô hình Linear Regression dự báo tác động của: M2, Lạm phát (INF), Lãi suất (R), Thương mại (TRADE) tới GDP.")
        
        features = ['M2', 'INF', 'R', 'TRADE']
        if all(col in df.columns for col in features) and 'GDP' in df.columns:
            df_pred = df.dropna()
            if not df_pred.empty:
                X = df_pred[features]
                y = df_pred['GDP']
                model = LinearRegression()
                model.fit(X.values, y)
                y_pred = model.predict(X.values)
                
                mse = mean_squared_error(y, y_pred)
                mae = mean_absolute_error(y, y_pred)
                rmse = np.sqrt(mse)
                
                col1, col2, col3 = st.columns(3)
                col1.metric("MSE", f"{mse:.2f}")
                col2.metric("RMSE", f"{rmse:.2f}")
                col3.metric("MAE", f"{mae:.2f}")
                
                st.markdown("---")
                st.subheader("Giả lập Chính sách")
                
                c1, c2 = st.columns(2)
                m2_val = c1.slider("Cung tiền M2 (% GDP)", float(df['M2'].min()) - 10.0, float(df['M2'].max()) + 20.0, float(df['M2'].mean()))
                inf_val = c1.slider("Lạm phát - INF (%)", float(df['INF'].min()) - 2.0, float(df['INF'].max()) + 5.0, float(df['INF'].mean()))
                r_val = c2.slider("Lãi suất thực - R (%)", float(df['R'].min()) - 5.0, float(df['R'].max()) + 5.0, float(df['R'].mean()))
                trade_val = c2.slider("Trade (% GDP)", float(df['TRADE'].min()) - 10.0, float(df['TRADE'].max()) + 20.0, float(df['TRADE'].mean()))
                
                predict_val = model.predict([[m2_val, inf_val, r_val, trade_val]])
                st.success(f"Dự báo Mức tăng trưởng GDP: **{predict_val[0]:.2f} %**")

else:
    tab1, tab2 = st.tabs(["Tổng quan Dữ liệu IMF", "Trực quan hóa (Plotly)"])

    with tab1:
        st.subheader(f"Dữ liệu thô từ Quỹ Tiền Tệ Quốc Tế - {countries.get(selected_country_code, selected_country_code)}")
        st.dataframe(df.style.highlight_max(axis=0))
        st.subheader("Thống kê Mô tả")
        st.dataframe(df.describe())

    with tab2:
        st.subheader("Biểu đồ Phân tích (IMF Data)")
        
        # Line chart GDP Nominal
        if 'NGDPD' in df.columns:
            fig_gdp = px.line(df.reset_index(), x='year', y='NGDPD', markers=True,
                              title="Tăng trưởng GDP Danh nghĩa (NGDPD) - Đơn vị quy chiếu: Tỷ",
                              labels={'NGDPD': 'Nominal GDP', 'year': 'Năm'})
            st.plotly_chart(fig_gdp, use_container_width=True)
            
        # Bar chart for Balance of Payment Reserve
        if 'R_F' in df.columns and 'R_FR2' in df.columns:
            fig_bop = go.Figure()
            fig_bop.add_trace(go.Bar(x=df.index, y=df['R_F'], name='Dự trữ Tín dụng Khung (R_F)'))
            fig_bop.add_trace(go.Bar(x=df.index, y=df['R_FR2'], name='Dự trữ Khác (R_FR2)'))
            fig_bop.update_layout(title_text="Cán cân Thanh toán / Phân tách Dự trữ Ngoại hối (BOP)", barmode='group')
            st.plotly_chart(fig_bop, use_container_width=True)
