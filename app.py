import streamlit as st
import pandas as pd
import random
import io

# Import từ các module của mình
from data_generator import generate_demographics_simple, generate_continuous_data, apply_ttest_anova_bias, convert_to_likert
from data_checker import cronbach_alpha, run_regression, run_anova
st.set_page_config(page_title="SPSS Pro All-in-One", layout="wide")

# --- HỆ THỐNG ĐĂNG NHẬP CHUYÊN NGHIỆP ---
# 1. Khai báo danh sách User và Password ở đây (bạn có thể thêm bớt tùy ý)
USER_CREDENTIALS = {
    "admin": "Nekachi1300"
    
}

if "authenticated" not in st.session_state:
    st.session_state.authenticated = False

# Màn hình đăng nhập
if not st.session_state.authenticated:
    st.markdown("<h1 style='text-align: center;'>🔐 ĐĂNG NHẬP HỆ THỐNG</h1>", unsafe_allow_html=True)
    st.markdown("<p style='text-align: center;'>Vui lòng đăng nhập để sử dụng Trình tạo dữ liệu SPSS</p>", unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        with st.form("login_form"):
            username = st.text_input("👤 Tên đăng nhập:")
            password = st.text_input("🔑 Mật khẩu:", type="password")
            submit_button = st.form_submit_button("🚀 Đăng nhập", use_container_width=True)
            
            if submit_button:
                if username in USER_CREDENTIALS and USER_CREDENTIALS[username] == password:
                    st.session_state.authenticated = True
                    st.session_state.current_user = username
                    st.rerun() # Tải lại trang để vào app
                else:
                    st.error("❌ Sai tên đăng nhập hoặc mật khẩu!")
    st.stop() # Chặn không cho code bên dưới chạy nếu chưa đăng nhập

# Nút Đăng xuất (Hiển thị ở thanh Sidebar)
with st.sidebar:
    st.success(f"Xin chào, **{st.session_state.current_user}**!")
    if st.button("🚪 Đăng xuất"):
        st.session_state.authenticated = False
        st.rerun()
# ----------------------------------------



st.title("🚀 Web App: Trình Tạo & Khám Data Tự Động (Modular)")

st.header("1. Thông số Cơ bản")
col_N, col_M, col_S = st.columns(3)
with col_N: N = st.number_input("Cỡ mẫu (N):", 30, 1000, 150, 10)
with col_M: mean_target = st.slider("Trung bình Likert:", 3.0, 4.5, 3.8, 0.1)
with col_S: std_target = st.slider("Độ lệch chuẩn:", 0.4, 1.2, 0.8, 0.1)

st.markdown("---")
st.header("2. Khai báo Cấu trúc Mô hình")
col1, col2, col3, col4 = st.columns(4)

with col1:
    df_demo_init = pd.DataFrame([{"Tên Biến": "GioiTinh", "Số Nhóm": 2}, {"Tên Biến": "DoTuoi", "Số Nhóm": 3}])
    demo_editor = st.data_editor(df_demo_init, num_rows="dynamic", use_container_width=True, hide_index=True)
with col2:
    df_indep_init = pd.DataFrame([{"Tên Biến": "SP", "Số Câu": 4}, {"Tên Biến": "GC", "Số Câu": 4}, {"Tên Biến": "NV", "Số Câu": 4}])
    indep_editor = st.data_editor(df_indep_init, num_rows="dynamic", use_container_width=True, hide_index=True)
with col3:
    df_med_init = pd.DataFrame(columns=["Tên Biến", "Số Câu"]) 
    med_editor = st.data_editor(df_med_init, num_rows="dynamic", use_container_width=True, hide_index=True)
with col4:
    df_dep_init = pd.DataFrame([{"Tên Biến": "HL", "Số Câu": 3}])
    dep_editor = st.data_editor(df_dep_init, num_rows="dynamic", use_container_width=True, hide_index=True)

def parse_editor(df, val_col):
    result = {}
    for _, row in df.iterrows():
        name = str(row["Tên Biến"]).strip()
        if name and name.lower() not in ["none", "nan"]:
            try: result[name] = int(row[val_col])
            except: result[name] = 1
    return result

demo_dict = parse_editor(demo_editor, "Số Nhóm")
indep_dict = parse_editor(indep_editor, "Số Câu")
med_dict = parse_editor(med_editor, "Số Câu")
dep_dict = parse_editor(dep_editor, "Số Câu")

construct_items = {**indep_dict, **med_dict, **dep_dict}
indep_vars = list(indep_dict.keys())
med_vars = list(med_dict.keys())
dep_var = list(dep_dict.keys())[0] if dep_dict else ""

if not indep_vars or not dep_var:
    st.warning("⚠️ Vui lòng nhập ít nhất 1 biến Độc lập và 1 biến Phụ thuộc!")
    st.stop()

st.markdown("---")
st.header("3. Thiết lập T-Test/ANOVA, Beta & Alpha")
bias_config = {}
# T-Test / ANOVA
if demo_dict:
    st.subheader("Can thiệp Khác biệt thống kê")
    for demo_var, num_cats in demo_dict.items():
        col_name, col_select = st.columns([1, 4])
        with col_name: st.markdown(f"**{demo_var}**")
        with col_select:
            cat_opts = ["Không tạo khác biệt"] + [f"Nhóm {i}" for i in range(1, num_cats + 1)]
            selected = st.selectbox("Chọn:", cat_opts, key=f"bias_{demo_var}", label_visibility="collapsed")
            if selected != "Không tạo khác biệt":
                selected_cat = int(selected.split(" ")[1]) 
                auto_bias = round(random.uniform(0.4, 0.8) * random.choice([-1, 1]), 2)
                if demo_var not in bias_config: bias_config[demo_var] = {}
                bias_config[demo_var][selected_cat] = auto_bias

# Hệ số Beta & Alpha
col_b, col_a = st.columns(2)
with col_b:
    st.subheader("Cấu trúc Tác động (Beta)")
    paths = [{'Từ': x, 'Tác động đến': m} for m in med_vars for x in indep_vars] + \
            [{'Từ': x, 'Tác động đến': dep_var} for x in indep_vars] + \
            [{'Từ': m, 'Tác động đến': dep_var} for m in med_vars]
    path_keys = f"{','.join(indep_vars)}_{','.join(med_vars)}_{dep_var}"
    
    impact_levels = ["Chủ chốt (Top 1)", "Mạnh", "Vừa", "Yếu", "Loại (Sig > 0.05)"]
    
    if 'path_df' not in st.session_state or st.session_state.get('path_keys') != path_keys:
        for i, p in enumerate(paths): 
            # Tự động gán mức độ giảm dần theo danh sách cho có sẵn
            p['Mức độ'] = impact_levels[min(i, len(impact_levels)-2)] 
        st.session_state.path_df = pd.DataFrame(paths)
        st.session_state.path_keys = path_keys

    # Tạo bảng có Dropdown list
    edited_paths = st.data_editor(
        st.session_state.path_df, 
        column_config={
            "Mức độ": st.column_config.SelectboxColumn(
                "Mức độ tác động",
                help="Chọn sức mạnh của biến X lên Y",
                options=impact_levels,
                required=True
            )
        },
        use_container_width=True, 
        hide_index=True
    )

model_paths = {}
for _, row in edited_paths.iterrows():
    if row['Tác động đến'] not in model_paths: model_paths[row['Tác động đến']] = {}
    model_paths[row['Tác động đến']][row['Từ']] = row['Mức độ']

with col_a:
    st.subheader("Cronbach's Alpha")
    all_survey_vars = indep_vars + med_vars + [dep_var]
    if 'alpha_df' not in st.session_state or st.session_state.get('alpha_keys') != path_keys: 
        alpha_data = [{"Thang đo": v, "Alpha mục tiêu": round(random.uniform(0.78, 0.88), 2)} for v in all_survey_vars]
        st.session_state.alpha_df = pd.DataFrame(alpha_data)
        st.session_state.alpha_keys = path_keys 

    if st.button("🎲 Random Alpha"):
        st.session_state.alpha_df["Alpha mục tiêu"] = [round(random.uniform(0.75, 0.89), 2) for _ in range(len(st.session_state.alpha_df))]
    edited_alphas = st.data_editor(st.session_state.alpha_df, use_container_width=True, hide_index=True)

alpha_targets = {row['Thang đo']: float(row['Alpha mục tiêu']) for _, row in edited_alphas.iterrows()}

st.markdown("---")
# =====================================================================
# GỌI HÀM XỬ LÝ
# =====================================================================
if st.button("🚀 TẠO VÀ KIỂM TRA DỮ LIỆU", type="primary", use_container_width=True):
    with st.spinner('Đang kết nối các phân hệ và chạy kiểm định...'):
        # Gọi phân hệ Generator
        df_demo = generate_demographics_simple(N, demo_dict)
        df_continuous = generate_continuous_data(N, construct_items, model_paths, indep_vars, alpha_targets)
        df_combined = pd.concat([df_demo, df_continuous], axis=1)
        df_combined = apply_ttest_anova_bias(df_combined, bias_config, dep_var)
        
        survey_cols = [col for col in df_combined.columns if col not in df_demo.columns]
        df_likert = convert_to_likert(df_combined[survey_cols], mean_target, std_target)
        df_final = pd.concat([df_demo, df_likert], axis=1)
        
        output = io.BytesIO()
        with pd.ExcelWriter(output, engine='openpyxl') as writer:
            df_final.to_excel(writer, index=False, sheet_name="Data")
        st.session_state['excel_data'] = output.getvalue()
        st.session_state['df_final'] = df_final
        
if 'df_final' in st.session_state:
    df_final = st.session_state['df_final']
    demo_cols = list(demo_dict.keys())
    st.success("🎉 Dữ liệu đã được tạo thành công!")
    
    df_mean = df_final.copy()
    all_constructs = indep_vars + med_vars + [dep_var]
    for construct in all_constructs:
        cols = [c for c in df_final.columns if c.startswith(construct) and c not in demo_cols]
        if cols: df_mean[construct] = df_final[cols].mean(axis=1)

    tab1, tab2, tab3 = st.tabs(["📊 1. Độ tin cậy (Alpha)", "📈 2. Hồi quy", "⚖️ 3. Khác biệt (ANOVA)"])
    
    # Gọi phân hệ Checker
    with tab1:
        alpha_results = []
        for construct in all_constructs:
            cols = [c for c in df_final.columns if c.startswith(construct) and c not in demo_cols]
            if len(cols) > 1:
                alpha = cronbach_alpha(df_final[cols])
                status = "✅ Tốt" if 0.7 <= alpha <= 0.9 else ("⚠️ Hơi cao" if alpha > 0.9 else "❌ Kém")
                alpha_results.append({"Thang đo": construct, "Cronbach's Alpha": alpha, "Đánh giá": status})
        st.table(pd.DataFrame(alpha_results))

    with tab2:
        try:
            r2, adj_r2, reg_results = run_regression(df_mean, indep_vars, dep_var)
            c1, c2 = st.columns(2)
            c1.metric("R-Square (R²)", r2)
            c2.metric("Adjusted R-Square", adj_r2)
            st.table(pd.DataFrame(reg_results))
        except Exception as e:
            st.error(f"Lỗi Hồi quy: {e}")

    with tab3:
        anova_results = run_anova(df_final, df_mean, demo_cols, dep_var)
        if anova_results: st.table(pd.DataFrame(anova_results))
        else: st.info("Không có biến nhân khẩu học nào được kiểm tra.")

    st.download_button("⬇️ CHỐT ĐƠN! TẢI FILE EXCEL VỀ MÁY", st.session_state['excel_data'], f"Data_SPSS_N{N}_HoanHao.xlsx", type="primary", use_container_width=True)   