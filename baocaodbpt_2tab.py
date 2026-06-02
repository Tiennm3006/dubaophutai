import streamlit as st
import pandas as pd
import numpy as np
import io
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score, TimeSeriesSplit
from datetime import datetime

# Tiêu đề ứng dụng
st.title("Dự báo Thương phẩm - Random Forest tinh chỉnh & Hồi quy đa biến")

# Tinh chỉnh thông số Random Forest trên giao diện sidebar dùng chung
st.sidebar.header("Chỉnh thông số Random Forest")
n_estimators = st.sidebar.slider("Số cây (n_estimators)", 100, 2000, 1000, 100)
max_depth = st.sidebar.slider("Độ sâu tối đa (max_depth)", 2, 20, 8, 1)
min_samples_split = st.sidebar.slider("Số mẫu tối thiểu để chia nhánh (min_samples_split)", 2, 20, 2, 1)
min_samples_leaf = st.sidebar.slider("Số mẫu tối thiểu ở lá (min_samples_leaf)", 1, 20, 1, 1)
random_state = 42

# Khởi tạo 2 tabs
tab1, tab2 = st.tabs(["Dự báo Tháng", "KH trên 1tr kWh"])

# ==============================================================
# TAB 1: DÀNH CHO FILE DỰ BÁO THÁNG CŨ
# ==============================================================
with tab1:
    st.header("Chạy dữ liệu Dự báo Tháng")
    # key="file1" để không bị nhầm lẫn thành phần uploader giữa các tab
    uploaded_file_1 = st.file_uploader("Tải lên file Excel dữ liệu (Dự báo Tháng)", type=["xlsx"], key="file1")
    
    if uploaded_file_1:
        # Đọc dữ liệu
        df = pd.read_excel(uploaded_file_1, sheet_name=0)
        df.columns = df.columns.str.strip()

        # Xác định dữ liệu train và dữ liệu dự báo (THƯƠNG PHẨM = 0 là dòng dự báo)
        df_train = df[df['THƯƠNG PHẨM'] > 0].copy()
        df_predict = df[df['THƯƠNG PHẨM'] == 0].copy()
        if df_predict.empty:
            st.warning("Không có dòng nào để dự báo (THƯƠNG PHẨM = 0).")
        else:
            # Chọn biến độc lập từ cột 3 đến cột 12
            X_train = df_train.iloc[:, 2:12]
            y_train = df_train['THƯƠNG PHẨM']
            X_predict = df_predict.iloc[:, 2:12]

            tscv = TimeSeriesSplit(n_splits=5)

            # Random Forest
            rf_model = RandomForestRegressor(
                n_estimators=n_estimators,
                max_depth=max_depth,
                min_samples_split=min_samples_split,
                min_samples_leaf=min_samples_leaf,
                random_state=random_state
            )
            rf_cv_scores = cross_val_score(rf_model, X_train, y_train, cv=tscv, scoring='neg_mean_absolute_error')
            rf_cv_mae = -np.mean(rf_cv_scores)
            rf_model.fit(X_train, y_train)
            rf_pred_no_error = rf_model.predict(X_predict)
            rf_pred_with_error = rf_pred_no_error + rf_cv_mae

            # Hồi quy đa biến
            lr_model = LinearRegression()
            lr_cv_scores = cross_val_score(lr_model, X_train, y_train, cv=tscv, scoring='neg_mean_absolute_error')
            lr_cv_mae = -np.mean(lr_cv_scores)
            lr_model.fit(X_train, y_train)
            lr_pred_no_error = lr_model.predict(X_predict)
            lr_pred_with_error = lr_pred_no_error + lr_cv_mae

            # Tổng hợp kết quả
            result_df = pd.DataFrame({
                'Tháng/Năm': df_predict['THÁNG/NĂM'].values,
                'Random Forest (không cộng sai số)': rf_pred_no_error,
                'Random Forest (cộng sai số)': rf_pred_with_error,
                'Hồi quy đa biến (không cộng sai số)': lr_pred_no_error,
                'Hồi quy đa biến (cộng sai số)': lr_pred_with_error,
            })

            st.write("### Kết quả dự báo")
            st.dataframe(result_df)

            # So sánh sai số
            mae_df = pd.DataFrame({
                'Phương pháp': ['Random Forest', 'Hồi quy đa biến'],
                'MAE (TimeSeriesSplit)': [rf_cv_mae, lr_cv_mae]
            })
            st.write("### So sánh sai số trung bình (MAE)")
            st.dataframe(mae_df)

            # Xuất file Excel
            now = datetime.now()
            timestamp = now.strftime("%Y-%m-%d_%H%M")
            output_filename = f"DuBao_Thang_{timestamp}.xlsx"
            output = io.BytesIO()
            with pd.ExcelWriter(output, engine='openpyxl') as writer:
                result_df.to_excel(writer, index=False, sheet_name='Kết quả dự báo')
                mae_df.to_excel(writer, index=False, sheet_name='So sánh MAE')
            output.seek(0)
            st.download_button(
                label="Tải kết quả dự báo dưới dạng Excel",
                data=output,
                file_name=output_filename,
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                key="download_btn_1"
            )

# ==============================================================
# TAB 2: DÀNH CHO FILE KH TREN 1TR kWh
# ==============================================================
with tab2:
    st.header("Chạy dữ liệu KH trên 1tr kWh")
    uploaded_file_2 = st.file_uploader("Tải lên file Excel dữ liệu (KH trên 1tr kWh)", type=["xlsx"], key="file2")
    
    if uploaded_file_2:
        df = pd.read_excel(uploaded_file_2, sheet_name=0)
        df.columns = df.columns.str.strip()
        
        target_col = 'nhóm KH>1tr'
        if target_col not in df.columns:
            st.error(f"Không tìm thấy cột '{target_col}' trong file.")
        else:
            # Xác định dữ liệu train và dữ báo
            df_train = df[df[target_col] > 0].copy()
            df_predict = df[df[target_col] == 0].copy()
            
            if df_predict.empty:
                st.warning(f"Không có dòng nào để dự báo ({target_col} = 0).")
            else:
                # File này có thể có số lượng cột biến đầu vào nhiều hơn, lấy từ cột 3 trở đi
                X_train = df_train.iloc[:, 2:]
                y_train = df_train[target_col]
                X_predict = df_predict.iloc[:, 2:]

                tscv = TimeSeriesSplit(n_splits=5)

                # Random Forest
                rf_model = RandomForestRegressor(
                    n_estimators=n_estimators, max_depth=max_depth,
                    min_samples_split=min_samples_split, min_samples_leaf=min_samples_leaf,
                    random_state=random_state
                )
                rf_cv_scores = cross_val_score(rf_model, X_train, y_train, cv=tscv, scoring='neg_mean_absolute_error')
                rf_cv_mae = -np.mean(rf_cv_scores)
                rf_model.fit(X_train, y_train)
                rf_pred_no_error = rf_model.predict(X_predict)
                rf_pred_with_error = rf_pred_no_error + rf_cv_mae

                # Hồi quy đa biến
                lr_model = LinearRegression()
                lr_cv_scores = cross_val_score(lr_model, X_train, y_train, cv=tscv, scoring='neg_mean_absolute_error')
                lr_cv_mae = -np.mean(lr_cv_scores)
                lr_model.fit(X_train, y_train)
                lr_pred_no_error = lr_model.predict(X_predict)
                lr_pred_with_error = lr_pred_no_error + lr_cv_mae

                # Tổng hợp kết quả
                result_df = pd.DataFrame({
                    'Tháng/Năm': df_predict['THÁNG/NĂM'].values,
                    'Random Forest (không cộng sai số)': rf_pred_no_error,
                    'Random Forest (cộng sai số)': rf_pred_with_error,
                    'Hồi quy đa biến (không cộng sai số)': lr_pred_no_error,
                    'Hồi quy đa biến (cộng sai số)': lr_pred_with_error,
                })

                st.write("### Kết quả dự báo")
                st.dataframe(result_df)

                # So sánh sai số
                mae_df = pd.DataFrame({
                    'Phương pháp': ['Random Forest', 'Hồi quy đa biến'],
                    'MAE (TimeSeriesSplit)': [rf_cv_mae, lr_cv_mae]
                })
                st.write("### So sánh sai số trung bình (MAE)")
                st.dataframe(mae_df)

                # Xuất file Excel
                now = datetime.now()
                timestamp = now.strftime("%Y-%m-%d_%H%M")
                output_filename = f"DuBao_KHTren1tr_{timestamp}.xlsx"
                output = io.BytesIO()
                with pd.ExcelWriter(output, engine='openpyxl') as writer:
                    result_df.to_excel(writer, index=False, sheet_name='Kết quả dự báo')
                    mae_df.to_excel(writer, index=False, sheet_name='So sánh MAE')
                output.seek(0)
                st.download_button(
                    label="Tải kết quả dự báo dưới dạng Excel",
                    data=output,
                    file_name=output_filename,
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    key="download_btn_2"
                )