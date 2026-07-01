import os
if os.name == 'nt':
    try:
        import ctypes
        # Mask floating-point exceptions to avoid OverflowError on Windows (SSE2 & x87)
        try:
            ctypes.cdll.msvcrt._controlfp(0x0008001f, 0x0008001f)
        except Exception:
            ctypes.cdll.msvcrt._control87(0x0008001f, 0x0008001f)
    except Exception:
        pass

import numpy as np
import streamlit as st
import cv2
import tempfile
import time
import urllib.request
import pandas as pd
import plotly.express as px
from PIL import Image
from detector import StoreTracker

# Page Configuration
st.set_page_config(
    page_title="AI Store Analytics - YOLO11 Tracking",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Sleek CSS for Dark Glassmorphic Dashboard
st.markdown("""
<style>
    /* Dark Theme Core Adjustments */
    .stApp, [data-testid="stAppViewContainer"], .main, [data-testid="stHeader"] {
        background-color: #0b0f19 !important;
    }
    
    /* General text visibility */
    body, .stMarkdown, p, span, div[data-testid="stMarkdownContainer"] {
        color: #f1f5f9 !important;
    }
    
    /* Style Streamlit Tabs */
    button[data-baseweb="tab"] {
        color: #94a3b8 !important;
        background-color: transparent !important;
        border-bottom: 2px solid transparent !important;
        transition: all 0.3s ease !important;
    }
    button[data-baseweb="tab"]:hover {
        color: #00f2fe !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        color: #00f2fe !important;
        border-bottom: 2px solid #00f2fe !important;
        font-weight: 700 !important;
    }
    
    /* Style all Streamlit labels/texts to be clearly visible */
    label, 
    [data-testid="stWidgetLabel"] p, 
    .stWidgetLabel,
    div[data-testid="stMarkdownContainer"] p,
    div[role="radiogroup"] label {
        color: #e2e8f0 !important;
        font-weight: 500 !important;
    }
    
    /* Title Styling */
    .title-text {
        font-family: 'Inter', sans-serif;
        background: linear-gradient(135deg, #00f2fe 0%, #4facfe 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
        font-size: 2.8rem;
        margin-bottom: 0.2rem;
    }
    
    .subtitle-text {
        color: #94a3b8 !important;
        font-size: 1.1rem;
        margin-bottom: 2rem;
        font-weight: 400;
    }
    
    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background-color: #111827 !important;
        border-right: 1px solid #1f2937;
    }
    
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
    section[data-testid="stSidebar"] div[data-testid="stMarkdownContainer"] p {
        color: #f3f4f6 !important;
    }
    
    /* Slider value labels */
    div[data-testid="stThumbValue"] {
        color: #ffffff !important;
        font-weight: bold;
    }
    
    /* Card design */
    .glass-card {
        background: rgba(17, 24, 39, 0.7);
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 16px;
        padding: 24px;
        backdrop-filter: blur(12px);
        box-shadow: 0 10px 30px -10px rgba(0,0,0,0.5);
        margin-bottom: 20px;
    }
    
    /* Headers inside blocks */
    h3 {
        color: #f1f5f9 !important;
        font-weight: 600 !important;
        font-size: 1.3rem !important;
        margin-bottom: 1rem !important;
    }
    
    /* Streamlit widgets custom colors */
    div[data-baseweb="select"] > div {
        background-color: #1f2937 !important;
        color: #f3f4f6 !important;
        border-color: #374151 !important;
    }
    
    /* File uploader background, border and text styling */
    [data-testid="stFileUploaderDropzone"] {
        background-color: #1f2937 !important;
        border: 2px dashed #4b5563 !important;
        border-radius: 12px !important;
    }
    
    [data-testid="stFileUploaderDropzone"] * {
        color: #e2e8f0 !important;
    }
    
    [data-testid="stFileUploaderDropzone"] button {
        background-color: #374151 !important;
        color: #ffffff !important;
        border: 1px solid #4b5563 !important;
    }
    
    /* Custom style for buttons */
    div[data-testid="stButton"] button {
        border-radius: 8px !important;
        font-weight: 600 !important;
        transition: all 0.2s ease-in-out !important;
    }
    
    /* Primary buttons (🟢 BẮT ĐẦU) */
    div[data-testid="stButton"] button[kind="primary"] {
        background: linear-gradient(135deg, #059669 0%, #10b981 100%) !important;
        color: #ffffff !important;
        border: none !important;
    }
    div[data-testid="stButton"] button[kind="primary"]:hover {
        background: linear-gradient(135deg, #047857 0%, #059669 100%) !important;
        box-shadow: 0 0 12px rgba(16, 185, 129, 0.4) !important;
        transform: translateY(-1px);
    }

    /* Secondary/Default buttons (🔴 DỪNG, 🔄 RESET) */
    div[data-testid="stButton"] button:not([kind="primary"]) {
        background-color: #1f2937 !important;
        color: #f3f4f6 !important;
        border: 1px solid #374151 !important;
    }
    div[data-testid="stButton"] button:not([kind="primary"]):hover {
        background-color: #374151 !important;
        border-color: #ef4444 !important;
        color: #ef4444 !important;
        transform: translateY(-1px);
    }
</style>
""", unsafe_allow_html=True)

# Helper function to render modern metrics cards
def render_metric_card(title, value, gradient, border_color):
    return f"""
    <div style="
        background: {gradient};
        border: 1px solid {border_color};
        border-radius: 16px;
        padding: 20px;
        text-align: center;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.2);
        backdrop-filter: blur(8px);
        transition: transform 0.3s ease;
    ">
        <p style="margin: 0; font-size: 13px; font-weight: 600; text-transform: uppercase; letter-spacing: 1.2px; color: rgba(255, 255, 255, 0.75);">{title}</p>
        <p style="margin: 8px 0 0 0; font-size: 42px; font-weight: 800; color: #ffffff; text-shadow: 0 2px 4px rgba(0,0,0,0.3);">{value}</p>
    </div>
    """

# Ensure temporary directories exist locally in the project folder to avoid container permission issues
TEMP_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "temp_uploads")
os.makedirs(TEMP_DIR, exist_ok=True)

# Initialize Session States
if "tracker" not in st.session_state:
    st.session_state.tracker = None
if "processing" not in st.session_state:
    st.session_state.processing = False
if "chart_data" not in st.session_state:
    st.session_state.chart_data = pd.DataFrame(columns=["Time", "Total In", "Total Out", "Inside"])

# Page Header
col_header_logo, col_header_text = st.columns([1, 12])
with col_header_text:
    st.markdown('<h1 class="title-text">AI STORE ANALYTICS</h1>', unsafe_allow_html=True)
    st.markdown('<p class="subtitle-text">Hệ thống phát hiện, theo dõi khách hàng và phân tích bản đồ nhiệt độ thời gian thực sử dụng YOLOv11</p>', unsafe_allow_html=True)

# Sidebar Configuration
st.sidebar.markdown("<h2 style='color:#00f2fe;font-size:1.5rem;font-weight:700;'>CẤU HÌNH HỆ THỐNG</h2>", unsafe_allow_html=True)
st.sidebar.write("---")

# 1. Model Selection
model_size = st.sidebar.selectbox(
    "Mô hình YOLOv11",
    ["Nano (Nhẹ & Nhanh nhất)", "Small (Cân bằng)", "Medium (Độ chính xác cao)"],
    index=0
)
model_map = {
    "Nano (Nhẹ & Nhanh nhất)": "yolo11n.pt",
    "Small (Cân bằng)": "yolo11s.pt",
    "Medium (Độ chính xác cao)": "yolo11m.pt"
}
model_file = model_map[model_size]

# 2. Tracking Selection
tracker_choice = st.sidebar.selectbox(
    "Thuật toán Tracking",
    ["ByteTrack (Khuyên dùng)", "BoT-SORT"],
    index=0
)
tracker_file = "bytetrack.yaml" if "ByteTrack" in tracker_choice else "botsort.yaml"

# 3. Parameters Sliders
conf_threshold = st.sidebar.slider("Ngưỡng tự tin (Confidence)", 0.10, 0.90, 0.25, 0.05)
iou_threshold = st.sidebar.slider("Ngưỡng chồng lấp (IoU)", 0.10, 0.90, 0.45, 0.05)

st.sidebar.markdown("<h3 style='color:#f1f5f9;margin-top:1.5rem;'>NGUỒN DỮ LIỆU</h3>", unsafe_allow_html=True)
source_type = st.sidebar.radio(
    "Chọn nguồn video",
    ["Tải lên video của bạn", "Webcam trực tuyến"]
)

# Handle source input
video_source = None
if source_type == "Tải lên video của bạn":
    uploaded_file = st.sidebar.file_uploader("Chọn tệp video...", type=["mp4", "avi", "mov", "mkv"])
    if uploaded_file is not None:
        # Write to temp file
        temp_video = os.path.join(TEMP_DIR, "user_uploaded.mp4")
        with open(temp_video, "wb") as f:
            f.write(uploaded_file.read())
        video_source = temp_video
    else:
        st.sidebar.info("Vui lòng tải lên file video để bắt đầu.")
else:
    # Webcam
    video_source = 0

# Get original video details to set lines coordinates dynamically
preview_width, preview_height = 640, 480
if video_source is not None:
    cap_temp = cv2.VideoCapture(video_source)
    if cap_temp.isOpened():
        preview_width = int(cap_temp.get(cv2.CAP_PROP_FRAME_WIDTH))
        preview_height = int(cap_temp.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap_temp.release()

st.sidebar.markdown("<h3 style='color:#f1f5f9;margin-top:1.5rem;'>CẤU HÌNH VẠCH ĐẾM (LINE)</h3>", unsafe_allow_html=True)
line_dir = st.sidebar.selectbox("Hướng vạch đếm", ["Nằm ngang (Horizontal)", "Chiều dọc (Vertical)"])
reverse_dir = st.sidebar.checkbox("Đảo chiều đếm (In/Out)")

if line_dir == "Nằm ngang (Horizontal)":
    line_y = st.sidebar.slider("Vị trí trục Y của vạch", 10, preview_height - 10, int(preview_height * 0.6))
    line_x1 = st.sidebar.slider("Điểm đầu trục X (X1)", 0, preview_width, int(preview_width * 0.1))
    line_x2 = st.sidebar.slider("Điểm cuối trục X (X2)", 0, preview_width, int(preview_width * 0.9))
    p1 = (line_x1, line_y)
    p2 = (line_x2, line_y)
else:
    line_x = st.sidebar.slider("Vị trí trục X của vạch", 10, preview_width - 10, int(preview_width * 0.2))
    line_y1 = st.sidebar.slider("Điểm đầu trục Y (Y1)", 0, preview_height, int(preview_height * 0.1))
    line_y2 = st.sidebar.slider("Điểm cuối trục Y (Y2)", 0, preview_height, int(preview_height * 0.9))
    p1 = (line_x, line_y1)
    p2 = (line_x, line_y2)

# Instantiate / Reconfigure Tracker
if (st.session_state.tracker is None or 
    st.session_state.tracker.model_path != model_file or 
    st.session_state.tracker.tracker_type != tracker_file):
    
    st.session_state.tracker = StoreTracker(
        model_path=model_file,
        line_p1=p1,
        line_p2=p2,
        tracker_type=tracker_file
    )
else:
    st.session_state.tracker.set_line(p1, p2)

# Action Buttons
st.sidebar.write("---")
col_start, col_reset = st.sidebar.columns(2)

with col_start:
    if st.session_state.processing:
        if st.button("🔴 DỪNG", use_container_width=True):
            st.session_state.processing = False
            st.rerun()
    else:
        if st.button("🟢 BẮT ĐẦU", use_container_width=True, type="primary"):
            if video_source is not None:
                st.session_state.processing = True
                st.rerun()
            else:
                st.sidebar.warning("Không có nguồn video hợp lệ!")

with col_reset:
    if st.button("🔄 RESET", use_container_width=True):
        st.session_state.tracker.reset_counts()
        st.session_state.chart_data = pd.DataFrame(columns=["Time", "Total In", "Total Out", "Inside"])
        st.success("Đã reset dữ liệu thống kê!")
        st.rerun()

# ----------------- MAIN LAYOUT -----------------

# 3 Metric Cards Placeholders at the Top
col_in, col_out, col_inside = st.columns(3)

with col_in:
    metric_in_placeholder = st.empty()

with col_out:
    metric_out_placeholder = st.empty()

with col_inside:
    metric_inside_placeholder = st.empty()

def update_metrics(in_v, out_v, inside_v):
    metric_in_placeholder.markdown(
        render_metric_card(
            "TỔNG VÀO (IN)", 
            in_v, 
            "linear-gradient(135deg, #065f46 0%, #047857 100%)", 
            "rgba(16, 185, 129, 0.3)"
        ), 
        unsafe_allow_html=True
    )
    metric_out_placeholder.markdown(
        render_metric_card(
            "TỔNG RA (OUT)", 
            out_v, 
            "linear-gradient(135deg, #991b1b 0%, #b91c1c 100%)", 
            "rgba(239, 68, 68, 0.3)"
        ), 
        unsafe_allow_html=True
    )
    metric_inside_placeholder.markdown(
        render_metric_card(
            "KHÁCH TRONG TIỆM (INSIDE)", 
            inside_v, 
            "linear-gradient(135deg, #1e3a8a 0%, #1d4ed8 100%)", 
            "rgba(59, 130, 246, 0.3)"
        ), 
        unsafe_allow_html=True
    )

# Render initial values
in_val = st.session_state.tracker.in_count if st.session_state.tracker else 0
out_val = st.session_state.tracker.out_count if st.session_state.tracker else 0
inside_val = st.session_state.tracker.inside_count if st.session_state.tracker else 0
update_metrics(in_val, out_val, inside_val)

st.write("")

# Tabs for visual output
tab_live, tab_heatmap, tab_stats = st.tabs([
    "📹 LIVE DETECTION & TRACKING", 
    "🔥 DWELL TIME HEATMAP", 
    "📈 THỐNG KÊ & PHÂN TÍCH"
])

with tab_live:
    st.markdown("""
        <div style="margin-bottom: 10px;">
            <span style="background-color: #10b981; color: white; padding: 4px 8px; border-radius: 4px; font-size: 12px; font-weight: bold; margin-right: 8px;">LIVE</span>
            <span style="color: #94a3b8; font-size: 14px;">Hiển thị luồng video xử lý trực tiếp từ camera/file. Thể hiện khung bao nhận diện, ID theo dõi và vạch đếm.</span>
        </div>
    """, unsafe_allow_html=True)
    
    # Placeholders for Streamlit images
    live_placeholder = st.empty()

with tab_heatmap:
    st.markdown("""
        <div style="margin-bottom: 10px;">
            <span style="background-color: #f59e0b; color: white; padding: 4px 8px; border-radius: 4px; font-size: 12px; font-weight: bold; margin-right: 8px;">HEATMAP</span>
            <span style="color: #94a3b8; font-size: 14px;">Biểu đồ mật độ tập trung. Vùng màu đỏ/cam biểu thị nơi khách hàng dừng lại lâu hoặc đi lại nhiều nhất.</span>
        </div>
    """, unsafe_allow_html=True)
    
    heatmap_placeholder = st.empty()

with tab_stats:
    col_chart, col_table = st.columns([3, 2])
    
    with col_chart:
        st.markdown("### Đồ thị dòng khách theo thời gian")
        chart_placeholder = st.empty()
        
    with col_table:
        st.markdown("### Nhật ký thời gian lưu lại (Dwell Time)")
        table_placeholder = st.empty()
        
        # Download link
        download_placeholder = st.empty()

# ----------------- PROCESSING LOOP -----------------

if st.session_state.processing and video_source is not None:
    cap = cv2.VideoCapture(video_source)
    
    if not cap.isOpened():
        st.error("Không thể mở nguồn video!")
        st.session_state.processing = False
    else:
        # FPS counter & Loop control
        prev_time = 0
        
        # Setup plot update interval
        last_plot_update = 0
        plot_interval = 1.0 # Update charts every 1 second
        
        # Frame limit for webcam to avoid infinite overhead if disconnected
        frame_idx = 0
        
        while cap.isOpened() and st.session_state.processing:
            ret, frame = cap.read()
            if not ret:
                # Video file reached end
                if source_type != "Webcam trực tuyến":
                    st.info("Đã hoàn thành xử lý toàn bộ video!")
                else:
                    st.warning("Mất kết nối với webcam!")
                st.session_state.processing = False
                break
                
            frame_idx += 1
            
            # Subsample frame processing to increase speed (e.g. process every 2nd frame)
            # but track_history needs smooth inputs, so we process all frames but optionally resize
            # Resize frame for processing if it is too large (optimization)
            if frame.shape[1] > 1024:
                scale_ratio = 1024.0 / frame.shape[1]
                frame = cv2.resize(frame, (0, 0), fx=scale_ratio, fy=scale_ratio)
                # Rescale counting lines
                scaled_p1 = (int(p1[0] * scale_ratio), int(p1[1] * scale_ratio))
                scaled_p2 = (int(p2[0] * scale_ratio), int(p2[1] * scale_ratio))
                st.session_state.tracker.set_line(scaled_p1, scaled_p2)
            
            # Process frame using our tracker
            annotated_frame = st.session_state.tracker.process_frame(
                frame, 
                conf=conf_threshold, 
                iou=iou_threshold,
                reverse_direction=reverse_dir
            )
            
            # Generate heatmap overlay
            heatmap_frame = st.session_state.tracker.generate_heatmap_overlay(frame)
            
            # Calculate FPS
            curr_time = time.time()
            fps = 1 / (curr_time - prev_time) if prev_time > 0 else 0
            prev_time = curr_time
            
            # Put FPS counter on annotated frame
            cv2.putText(
                annotated_frame, 
                f"FPS: {fps:.1f}", 
                (15, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 
                0.7, 
                (0, 255, 0), 
                2, 
                lineType=cv2.LINE_AA
            )
            
            # Display image in Live Tab
            live_placeholder.image(cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB), use_container_width=True)
            
            # Display heatmap in Heatmap Tab
            heatmap_placeholder.image(cv2.cvtColor(heatmap_frame, cv2.COLOR_BGR2RGB), use_container_width=True)
            
            # Update metric labels on page in real-time
            update_metrics(
                st.session_state.tracker.in_count,
                st.session_state.tracker.out_count,
                st.session_state.tracker.inside_count
            )
            
            # Update stats chart and tables periodically
            if curr_time - last_plot_update > plot_interval:
                last_plot_update = curr_time
                
                # Append current counts to plot history
                timestamp_str = time.strftime('%H:%M:%S', time.localtime(curr_time))
                new_row = pd.DataFrame([{
                    "Time": timestamp_str, 
                    "Total In": st.session_state.tracker.in_count, 
                    "Total Out": st.session_state.tracker.out_count, 
                    "Inside": st.session_state.tracker.inside_count
                }])
                
                # Keep last 50 data points for plotting
                st.session_state.chart_data = pd.concat([st.session_state.chart_data, new_row], ignore_index=True)
                if len(st.session_state.chart_data) > 50:
                    st.session_state.chart_data = st.session_state.chart_data.iloc[1:]
                
                # Update chart
                fig = px.line(
                    st.session_state.chart_data, 
                    x="Time", 
                    y=["Total In", "Total Out", "Inside"], 
                    labels={"value": "Số lượng người", "variable": "Chỉ số"},
                    template="plotly_dark",
                    color_discrete_map={
                        "Total In": "#10b981", 
                        "Total Out": "#ef4444", 
                        "Inside": "#3b82f6"
                    }
                )
                fig.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
                )
                chart_placeholder.plotly_chart(fig, use_container_width=True)
                
                # Update Dwell Time Table
                if st.session_state.tracker.dwell_log:
                    df_dwell = pd.DataFrame(st.session_state.tracker.dwell_log)
                    # Clean headers for beauty
                    df_dwell.columns = ["ID", "Giờ vào", "Giờ ra", "Thời gian lưu (giây)", "Trạng thái vạch"]
                    table_placeholder.dataframe(
                        df_dwell.sort_values(by="ID", ascending=False).head(15), 
                        use_container_width=True,
                        hide_index=True
                    )
                    
                    # Show info to stop video to download
                    download_placeholder.info("Dừng xử lý để tải báo cáo CSV.")
                else:
                    table_placeholder.info("Chưa ghi nhận dữ liệu dwell time. Đang theo dõi...")
        
        cap.release()
        st.session_state.processing = False
        st.rerun()
else:
    # If not processing, show preview frame with line overlay
    if video_source is not None:
        cap_preview = cv2.VideoCapture(video_source)
        if cap_preview.isOpened():
            ret, frame = cap_preview.read()
            if ret:
                # Resize if too large
                if frame.shape[1] > 1024:
                    scale_ratio = 1024.0 / frame.shape[1]
                    frame = cv2.resize(frame, (0, 0), fx=scale_ratio, fy=scale_ratio)
                    scaled_p1 = (int(p1[0] * scale_ratio), int(p1[1] * scale_ratio))
                    scaled_p2 = (int(p2[0] * scale_ratio), int(p2[1] * scale_ratio))
                else:
                    scaled_p1 = p1
                    scaled_p2 = p2
                
                # Draw the static counting line
                cv2.line(frame, scaled_p1, scaled_p2, (0, 0, 255), 3, lineType=cv2.LINE_AA)
                cv2.circle(frame, scaled_p1, 6, (0, 255, 0), -1)
                cv2.circle(frame, scaled_p2, 6, (0, 255, 0), -1)
                cv2.putText(
                    frame, 
                    "Vach Dem (Kinh do)", 
                    (scaled_p1[0], scaled_p1[1] - 10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 
                    0.6, 
                    (255, 255, 255), 
                    2, 
                    lineType=cv2.LINE_AA
                )
                
                # Display in tabs
                live_placeholder.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), use_container_width=True, caption="Xem trước vị trí vạch đếm. Điều chỉnh thanh trượt ở sidebar để căn chỉnh.")
                
                # Setup heatmap placeholder with black screen or placeholder image
                h, w = frame.shape[:2]
                placeholder_heat = np.zeros((h, w, 3), dtype=np.uint8)
                cv2.putText(
                    placeholder_heat, 
                    "Nhan Bat dau de tao ban do nhiet", 
                    (int(w * 0.2), int(h * 0.5)), 
                    cv2.FONT_HERSHEY_SIMPLEX, 
                    0.7, 
                    (100, 100, 100), 
                    2, 
                    lineType=cv2.LINE_AA
                )
                heatmap_placeholder.image(placeholder_heat, use_container_width=True)
            cap_preview.release()
            
    # Show instructions if not processing
    st.info("Nhấn 'BẮT ĐẦU' ở thanh menu bên trái để chạy hệ thống.")
    
    # Render final table and download button
    if st.session_state.tracker and st.session_state.tracker.dwell_log:
        df_dwell = pd.DataFrame(st.session_state.tracker.dwell_log)
        df_dwell.columns = ["ID", "Giờ vào", "Giờ ra", "Thời gian lưu (giây)", "Trạng thái vạch"]
        table_placeholder.dataframe(
            df_dwell.sort_values(by="ID", ascending=False).head(15), 
            use_container_width=True,
            hide_index=True
        )
        
        csv_data = df_dwell.to_csv(index=False).encode('utf-8')
        download_placeholder.download_button(
            label="📥 Xuất báo cáo Dwell Time (CSV)",
            data=csv_data,
            file_name='dwell_time_report.csv',
            mime='text/csv',
            use_container_width=True,
            key="final_download_button_key"
        )
    else:
        table_placeholder.info("Chưa ghi nhận dữ liệu dwell time.")
