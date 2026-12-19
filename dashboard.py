
from pathlib import Path
from datetime import datetime
from html import escape
import io
import uuid
import hashlib
import threading
import math

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import joblib
import common as c

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# =====================================================
# KONFIGURASI
# =====================================================

BASE = Path(__file__).resolve().parent
MODEL = BASE / "model_knn.pkl"

LABELS = list(c.LABELS)
FEATURES = list(c.FEATURES)

NAMES = {
    "Normal": "Normal",
    "Kurang_Sesuai": "Cukup Normal",
    "Tidak_Normal": "Tidak Normal"
}

EXTENSIONS = ["jpg", "jpeg", "png", "bmp", "webp"]

st.set_page_config(
    page_title="EggVision | IONOVA",
    page_icon="🥚",
    layout="wide",
    initial_sidebar_state="expanded"
)

for folder in [
    "Data_Sampel",
    "Data_Training",
    "Data_Test",
    "ROI_Sampel",
    "ROI_Training",
    "ROI_Test",
    "Dashboard_Output"
]:
    (BASE / folder).mkdir(
        parents=True, exist_ok=True
    )

for label in LABELS:
    (BASE / "Data_Training" / label).mkdir(
        parents=True, exist_ok=True
    )


# =====================================================
# HTML HELPER
# =====================================================

def html(content):
    content = " ".join(
        line.strip()
        for line in content.splitlines()
    )

    if hasattr(st, "html"):
        st.html(content)
    else:
        st.markdown(
            content,
            unsafe_allow_html=True
        )


# =====================================================
# DESAIN DASHBOARD IONOVA
# =====================================================

html("""
<style>

:root {
    --teal: #00536B;
    --yellow: #FFD43B;
    --background: #F3F6F8;
    --white: #FFFFFF;
    --border: #DCE5E9;
    --muted: #607D8B;
}

.stApp {
    background: #F3F6F8;
    color: #163B4A;
}

.block-container {
    max-width: 1600px !important;
    padding: 2.8rem 2rem 1.5rem !important;
}

[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stAppDeployButton"] {
    display: none !important;
}

#MainMenu {
    visibility: hidden;
}

footer {
    visibility: hidden;
}

/* SIDEBAR */

[data-testid="stSidebar"] {
    background: #00536B !important;
}

[data-testid="stSidebarUserContent"] {
    padding: 1rem !important;
}

[data-testid="stSidebar"]
[data-testid="stVerticalBlock"] {
    gap: 0.4rem !important;
}

[data-testid="stSidebar"] p {
    color: #FFFFFF;
}

[data-testid="stSidebar"] button {
    background: transparent;
    color: white;
    border: none !important;
    border-radius: 7px;
    min-height: 42px;
    padding: 10px 14px;
    justify-content: flex-start !important;
    text-align: left !important;
}

[data-testid="stSidebar"] button div {
    text-align: left !important;
    justify-content: flex-start !important;
}

[data-testid="stSidebar"] button p {
    text-align: left !important;
    color: white;
    font-size: 14px;
    width: 100%;
}

[data-testid="stSidebar"] button:hover {
    background: #176D86;
}

[data-testid="stSidebar"] button[kind="primary"] {
    background: #FFD43B !important;
    color: #00536B !important;
}

[data-testid="stSidebar"] button[kind="primary"] p {
    color: #00536B !important;
    font-weight: 700;
}

[data-testid="stSidebar"] hr {
    border-color: #397D94;
    margin: 12px 0;
}

/* BRAND */

.brand {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 12px 4px;
}

.egg-logo {
    width: 33px;
    height: 43px;
    background: #FFFFFF;
    border-radius: 50% 50% 46% 46% / 60% 60% 40% 40%;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}

.egg-yolk {
    width: 20px;
    height: 20px;
    background: #FFD43B;
    border-radius: 50%;
    margin-top: 6px;
}

.brand-name {
    color: #FFFFFF;
    font-size: 25px;
    font-weight: 800;
    line-height: 1.2;
}

.brand-subtitle {
    color: #FFD43B;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 2px;
    margin-top: 5px;
}

.menu-label {
    color: #A6CCD8;
    font-size: 10px;
    font-weight: 600;
    letter-spacing: 1.5px;
    margin: 8px 5px;
}

/* HEADER */

.ev-header {
    position: relative;
    overflow: hidden;
    background: #FFFFFF;
    border: 1px solid #DCE5E9;
    border-radius: 11px;
    min-height: 145px;
    padding: 22px 28px;
    box-sizing: border-box;
    margin-bottom: 12px;
}

/* Ornamen diagonal sejajar */

.ev-header::before,
.ev-header::after {
    content: none !important;
    display: none !important;
}

.header-decoration {
    position: absolute;
    right: 0;
    top: 0;
    bottom: 0;
    width: 190px;
    background: linear-gradient(
        125deg,
        transparent 0%,
        transparent 34%,
        #FFD43B 34%,
        #FFD43B 46%,
        #00536B 46%,
        #00536B 100%
    );
    pointer-events: none;
}

.header-content {
    position: relative;
    z-index: 2;
    max-width: calc(100% - 190px);
}

.header-brand {
    color: #00536B;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 2.5px;
    margin-bottom: 6px;
}

.header-title {
    color: #00536B;
    font-size: 34px;
    font-weight: 800;
    line-height: 1.2;
    margin-bottom: 6px;
}

.header-subtitle {
    color: #00536B;
    font-size: 15px;
    font-weight: 500;
    line-height: 1.5;
}

.header-description {
    color: #607D8B;
    font-size: 12px;
    margin-top: 4px;
}

/* TYPOGRAPHY */

h1 {
    color: #00536B !important;
    font-size: 26px !important;
}

h2 {
    color: #00536B !important;
    font-size: 21px !important;
}

h3 {
    color: #00536B !important;
    font-size: 17px !important;
}

[data-testid="stCaptionContainer"] {
    color: #607D8B !important;
}

/* PANEL */

[data-testid="stVerticalBlockBorderWrapper"] {
    background: #FFFFFF !important;
    border-radius: 9px;
}

[data-testid="stVerticalBlockBorderWrapper"] > div {
    border-radius: 9px;
}

/* METRIC */

[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #DCE5E9;
    border-radius: 9px;
    padding: 13px 16px;
}

[data-testid="stMetricLabel"] p {
    color: #607D8B;
    font-size: 13px;
}

[data-testid="stMetricValue"] {
    color: #00536B;
    font-size: 25px !important;
}

/* BUTTON */

.stButton button,
.stDownloadButton button {
    border-radius: 7px !important;
    min-height: 39px;
    font-size: 13px;
    font-weight: 600;
    white-space: normal;
}

.stMain button[kind="primary"] {
    background: #FFD43B !important;
    color: #00536B !important;
    border: none !important;
}

.stMain button[kind="primary"] p {
    color: #00536B !important;
}

.stMain button[kind="primary"]:hover {
    background: #F0C42B !important;
}

/* UPLOAD */

[data-testid="stFileUploaderDropzone"] {
    background: #FAFCFD;
    border: 1.5px dashed #A8C1CC;
    border-radius: 8px;
}

/* TABLE */

[data-testid="stDataFrame"] {
    border: 1px solid #DCE5E9;
    border-radius: 7px;
    overflow: hidden;
}

[data-testid="stDataFrame"] canvas {
    border-radius: 7px;
}

/* IMAGE */

[data-testid="stImage"] img {
    border-radius: 7px;
}

/* RGB COLOR */

.color-preview {
    display: flex;
    align-items: center;
    gap: 16px;
    background: #FFFFFF;
    border: 1px solid #DCE5E9;
    border-radius: 9px;
    padding: 14px;
}

.color-swatch {
    width: 65px;
    height: 65px;
    border-radius: 7px;
    border: 1px solid #DCE5E9;
    flex-shrink: 0;
}

.color-value {
    font-size: 22px;
    font-weight: 700;
    color: #00536B;
}

.color-label {
    color: #607D8B;
    font-size: 12px;
}

/* RGB BAR */

.rgb-row {
    display: flex;
    justify-content: space-between;
    font-size: 13px;
    font-weight: 600;
    color: #00536B;
    margin-top: 12px;
}

.rgb-track {
    height: 8px;
    border-radius: 5px;
    background: #E6EDF1;
    overflow: hidden;
    margin-top: 5px;
}

.rgb-fill {
    height: 100%;
    border-radius: 5px;
}

/* FOOTER */

.ev-footer {
    color: #82939C;
    text-align: center;
    font-size: 11px;
    border-top: 1px solid #DCE5E9;
    padding: 15px;
    margin-top: 25px;
}

/* RESPONSIVE */

@media(max-width: 768px) {

    .block-container {
        padding: 3rem 1rem 1rem !important;
    }

    .ev-header {
        padding: 18px;
    }

    .header-title {
        font-size: 27px;
    }

    .header-decoration {
        width: 65px;
    }

    .header-content {
        max-width: calc(100% - 55px);
    }

    .header-subtitle {
        font-size: 12px;
    }

}

</style>
""")


# =====================================================
# FUNGSI DATA
# =====================================================

def count_images(folder):

    return sum(
        1
        for path in Path(folder).rglob("*")
        if path.is_file()
        and path.suffix.lower() in c.EXT
    )


def load_data(name):

    csv_path = BASE / (name + ".csv")
    excel_path = BASE / (name + ".xlsx")

    try:

        if csv_path.exists():
            return pd.read_csv(csv_path)

        if excel_path.exists():
            return pd.read_excel(excel_path)

    except Exception as error:
        st.warning(f"Gagal membaca data: {error}")

    return pd.DataFrame()


def excel_bytes(df):

    buffer = io.BytesIO()

    with pd.ExcelWriter(
        buffer,
        engine="openpyxl"
    ) as writer:

        df.to_excel(
            writer,
            index=False,
            sheet_name="Data"
        )

        sheet = writer.sheets["Data"]

        from openpyxl.styles import (
            Font,
            PatternFill,
            Alignment
        )

        for cell in sheet[1]:

            cell.fill = PatternFill(
                "solid",
                fgColor="00536B"
            )

            cell.font = Font(
                bold=True,
                color="FFFFFF"
            )

            cell.alignment = Alignment(
                horizontal="center"
            )

        sheet.freeze_panes = "A2"
        sheet.auto_filter.ref = sheet.dimensions

        for column in sheet.columns:

            letter = column[0].column_letter

            length = max(
                len(str(cell.value or ""))
                for cell in column
            )

            sheet.column_dimensions[letter].width = (
                min(max(length + 3, 12), 45)
            )

    return buffer.getvalue()


def save_data(name, df):

    df.to_csv(
        BASE / (name + ".csv"),
        index=False
    )

    try:

        (BASE / (name + ".xlsx")).write_bytes(
            excel_bytes(df)
        )

    except PermissionError:

        st.warning(
            "CSV berhasil disimpan. "
            "Tutup file Excel untuk memperbarui XLSX."
        )


def append_data(name, df):

    old = load_data(name)

    combined = pd.concat(
        [old, df],
        ignore_index=True
    ).drop_duplicates()

    save_data(name, combined)


def digest(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


# =====================================================
# TABEL EXCEL
# =====================================================

def show_table(df, name, key=None):

    if df.empty:

        st.info("Belum ada data.")
        return

    display = df.copy()

    preferred = [
        "Gambar",
        "Kelompok",
        "R",
        "G",
        "B",
        "HEX",
        "Label",
        "Label_Aktual",
        "Prediksi",
        "Mode_ROI",
        "Jumlah_Piksel"
    ]

    first = [
        col for col in preferred
        if col in display.columns
    ]

    rest = [
        col for col in display.columns
        if col not in first
    ]

    display = display[first + rest]

    for col in [
        "Label",
        "Label_Aktual",
        "Prediksi"
    ]:

        if col in display.columns:

            display[col] = display[col].replace(
                NAMES
            )

    config = {}

    for channel in ["R", "G", "B"]:

        if channel in display.columns:

            config[channel] = (
                st.column_config.NumberColumn(
                    channel,
                    format="%.4f"
                )
            )

    if "Gambar" in display.columns:

        config["Gambar"] = (
            st.column_config.TextColumn(
                "Nama Gambar",
                width="large"
            )
        )

    st.dataframe(
        display,
        use_container_width=True,
        hide_index=True,
        height=min(
            420,
            max(145, 38 * len(display) + 40)
        ),
        column_config=config
    )

    left, right = st.columns([3, 1])

    left.caption(
        f"Total: {len(display)} data"
    )

    right.download_button(
        "Unduh Excel",
        data=excel_bytes(display),
        file_name=name + ".xlsx",
        mime=(
            "application/vnd.openxmlformats-"
            "officedocument.spreadsheetml.sheet"
        ),
        key="download_" + (key or name),
        use_container_width=True
    )


# =====================================================
# IMAGE PROCESSING
# =====================================================

@st.cache_resource
def processing_lock():

    return threading.RLock()


def process_image(path, output, rect=None):

    with processing_lock():

        old_mode = c.MODE
        old_mask = c.auto_mask

        try:

            c.MODE = "auto"

            if rect is not None:

                def manual_mask(image):

                    h, w = image.shape[:2]

                    x1, y1, x2, y2 = rect

                    mask = np.zeros(
                        (h, w),
                        dtype=np.uint8
                    )

                    mask[
                        int(y1 * h / 100):
                        int(np.ceil(y2 * h / 100)),
                        int(x1 * w / 100):
                        int(np.ceil(x2 * w / 100))
                    ] = 255

                    return mask

                c.auto_mask = manual_mask

            result = c.extract(path, output)

            if result is not None:

                result["Hash_Citra"] = digest(path)

                if rect is not None:
                    result["Mode_ROI"] = "Manual"

            return result

        finally:

            c.MODE = old_mode
            c.auto_mask = old_mask


# =====================================================
# VISUALISASI RGB
# =====================================================

def show_rgb(row):

    cols = st.columns(3)

    for col, channel in zip(
        cols,
        ["R", "G", "B"]
    ):

        col.metric(
            channel,
            f"{row[channel]:.2f}"
        )

    color = (
        f"#{round(row['R']):02X}"
        f"{round(row['G']):02X}"
        f"{round(row['B']):02X}"
    )

    pixels = int(row["Jumlah_Piksel"])

    html(f"""
    <div class="color-preview">
        <div class="color-swatch"
             style="background:{color}">
        </div>
        <div>
            <div class="color-label">
                Mean Color
            </div>
            <div class="color-value">
                {color}
            </div>
            <div class="color-label">
                {pixels:,} piksel ROI
            </div>
        </div>
    </div>
    """)

    colors = {
        "R": "#D94D4D",
        "G": "#329B64",
        "B": "#3979D5"
    }

    for channel in FEATURES:

        value = float(row[channel])

        percent = np.clip(
            value / 255 * 100,
            0,
            100
        )

        html(f"""
        <div class="rgb-row">
            <span>{channel}</span>
            <span>{value:.4f}</span>
        </div>
        <div class="rgb-track">
            <div class="rgb-fill"
                 style="width:{percent}%;
                 background:{colors[channel]}">
            </div>
        </div>
        """)

    st.caption(
        "RGB dihitung dari rata-rata seluruh "
        "piksel ROI setelah Gaussian Blur."
    )


# =====================================================
# FILE VALIDASI RGB
# =====================================================

def validation_file(path, output, row):

    blur_path = output / (
        "Blur_" + path.name + ".png"
    )

    mask_path = output / (
        "Mask_" + path.name + ".png"
    )

    if not blur_path.exists():
        return

    if not mask_path.exists():
        return

    blur = cv2.imdecode(
        np.fromfile(
            blur_path,
            dtype=np.uint8
        ),
        cv2.IMREAD_COLOR
    )

    mask = cv2.imdecode(
        np.fromfile(
            mask_path,
            dtype=np.uint8
        ),
        cv2.IMREAD_GRAYSCALE
    )

    if blur is None or mask is None:
        return

    x = int(row["X_ROI"])
    y = int(row["Y_ROI"])
    w = int(row["Lebar"])
    h = int(row["Tinggi"])

    cropped_mask = mask[y:y+h, x:x+w]

    if blur.shape[:2] != cropped_mask.shape:

        st.warning(
            "Dimensi ROI dan mask tidak sesuai."
        )

        return

    pixels = blur[cropped_mask > 0]

    n = len(pixels)

    if n == 0:
        return

    if n != int(row["Jumlah_Piksel"]):

        st.warning(
            "Jumlah piksel validasi tidak sesuai."
        )

        return

    width = math.isqrt(n)

    while n % width:
        width -= 1

    height = n // width

    if height > 8192:

        pixel_df = pd.DataFrame(
            pixels[:, ::-1],
            columns=["R", "G", "B"]
        )

        st.download_button(
            "Unduh Piksel ROI CSV",
            pixel_df.to_csv(index=False),
            file_name="Piksel_" + path.stem + ".csv",
            mime="text/csv",
            key="pixel_" + str(path)
        )

        return

    packed = pixels.reshape(
        height,
        width,
        3
    )

    success, buffer = cv2.imencode(
        ".png",
        packed
    )

    if success:

        st.download_button(
            "Unduh PNG Validasi RGB",
            buffer.tobytes(),
            file_name=(
                "Validasi_" + path.stem + ".png"
            ),
            mime="image/png",
            key="validation_" + str(path)
        )

        st.caption(
            "File berisi seluruh piksel ROI "
            "tanpa tambahan background hitam."
        )


# =====================================================
# PREVIEW PENGOLAHAN CITRA
# =====================================================

def show_preview(path, output, row):

    titles = [
        "Original Image",
        "ROI Detection",
        "Segmentation",
        "Gaussian Blur"
    ]

    paths = [
        path,
        output / ("Scan_" + path.name + ".png"),
        output / ("ROI_" + path.name + ".png"),
        output / ("Blur_" + path.name + ".png")
    ]

    columns = st.columns(4)

    for col, title, image in zip(
        columns,
        titles,
        paths
    ):

        with col:

            st.markdown(f"**{title}**")

            if image.exists():

                st.image(
                    str(image),
                    use_container_width=True
                )

            else:

                st.caption("Citra tidak tersedia.")

    st.divider()

    st.subheader("Hasil Ekstraksi RGB")

    show_rgb(row)

    st.caption(
        f"ROI Mode: {row['Mode_ROI']}"
    )

    validation_file(
        path,
        output,
        row
    )


# =====================================================
# SIDEBAR
# =====================================================

PAGES = [
    "Overview",
    "Ekstraksi RGB",
    "Dataset & Training",
    "Testing KNN",
    "Validasi RGB",
    "Evaluasi",
    "Riwayat"
]

ICONS = {
    "Overview": "▦",
    "Ekstraksi RGB": "◉",
    "Dataset & Training": "▤",
    "Testing KNN": "◇",
    "Validasi RGB": "✓",
    "Evaluasi": "▥",
    "Riwayat": "◷"
}

if (
    "page" not in st.session_state
    or st.session_state.page not in PAGES
):

    st.session_state.page = "Overview"


def navigate(page):

    st.session_state.page = page


with st.sidebar:

    html("""
    <div class="brand">
        <div class="egg-logo">
            <div class="egg-yolk"></div>
        </div>
        <div>
            <div class="brand-name">
                EggVision
            </div>
            <div class="brand-subtitle">
                BY IONOVA
            </div>
        </div>
    </div>
    """)

    st.divider()

    html(
        '<div class="menu-label">MAIN MENU</div>'
    )

    for page in PAGES:

        st.button(
            ICONS[page] + "   " + page,
            key="nav_" + page,
            use_container_width=True,
            type=(
                "primary"
                if st.session_state.page == page
                else "secondary"
            ),
            on_click=navigate,
            args=(page,)
        )

    st.divider()

    html("""
    <div style="
        color:#A6CCD8;
        font-size:11px;
        padding:8px;">
        IONOVA · EggVision
    </div>
    """)


menu = st.session_state.page


# =====================================================
# HEADER UTAMA
# =====================================================

html("""
<div class="ev-header">

    <div class="header-decoration"></div>

    <div class="header-content">

        <div class="header-brand">
            IONOVA
        </div>

        <div class="header-title">
            EggVision
        </div>

        <div class="header-subtitle">
            Salted Egg Color Classification
        </div>

        <div class="header-description">
            Image Processing &amp; Machine Learning
        </div>

    </div>

</div>
""")


# =====================================================
# 1. OVERVIEW
# =====================================================

if menu == "Overview":

    st.title("Overview")

    sample_count = count_images(
        BASE / "Data_Sampel"
    )

    train_count = count_images(
        BASE / "Data_Training"
    )

    initial_data = load_data(
        "hasil_rgb_sampel"
    )

    new_data = load_data(
        "dashboard_ekstraksi"
    )

    extraction = pd.concat(
        [initial_data, new_data],
        ignore_index=True
    )

    cols = st.columns(4)

    cols[0].metric(
        "Total Sampel",
        sample_count
    )

    cols[1].metric(
        "Data Training",
        train_count
    )

    cols[2].metric(
        "Hasil Ekstraksi",
        len(extraction)
    )

    cols[3].metric(
        "Model KNN",
        "Siap" if MODEL.exists()
        else "Belum Dilatih"
    )

    # TABEL LANGSUNG DITAMPILKAN

    with st.container(border=True):

        st.subheader(
            "Data Hasil Ekstraksi RGB"
        )

        st.caption(
            "Data hasil pengolahan citra kuning telur asin."
        )

        show_table(
            extraction,
            "hasil_rgb_sampel",
            key="overview_rgb"
        )

    left, right = st.columns([1, 1])

    with left:

        with st.container(border=True):

            st.subheader(
                "Distribusi Dataset"
            )

            distribution = pd.DataFrame({

                "Kelas": [
                    NAMES[label]
                    for label in LABELS
                ],

                "Jumlah": [
                    count_images(
                        BASE / "Data_Training" / label
                    )
                    for label in LABELS
                ]
            })

            st.dataframe(
                distribution,
                hide_index=True,
                use_container_width=True
            )

            if distribution["Jumlah"].sum() > 0:

                st.bar_chart(
                    distribution.set_index("Kelas"),
                    color="#00536B"
                )

    with right:

        with st.container(border=True):

            st.subheader(
                "Konfigurasi KNN"
            )

            configuration = pd.DataFrame({

                "Parameter": [
                    "Algorithm",
                    "K Value",
                    "Distance",
                    "Features",
                    "Scaling"
                ],

                "Konfigurasi": [
                    "K-Nearest Neighbor",
                    "3",
                    "Euclidean",
                    "Mean RGB",
                    "StandardScaler"
                ]
            })

            st.dataframe(
                configuration,
                hide_index=True,
                use_container_width=True
            )

    st.button(
        "Start Image Analysis",
        type="primary",
        on_click=navigate,
        args=("Ekstraksi RGB",)
    )


# =====================================================
# 2. EKSTRAKSI RGB DAN TESTING KNN
# =====================================================

elif menu in [
    "Ekstraksi RGB",
    "Testing KNN"
]:

    testing = menu == "Testing KNN"

    st.title(menu)

    if testing:

        st.caption(
            "Klasifikasi warna menggunakan model KNN."
        )

        if not MODEL.exists():

            st.warning(
                "Model belum dilatih. "
                "Lakukan training terlebih dahulu."
            )

    else:

        st.caption(
            "Ekstraksi nilai rata-rata RGB "
            "pada area kuning telur asin."
        )

    with st.container(border=True):

        st.subheader("Input Citra")

        source_options = (
            ["Upload Foto", "Folder Data_Test"]
            if testing
            else ["Upload Foto", "Folder Data_Sampel"]
        )

        source = st.radio(
            "Sumber Data",
            source_options,
            horizontal=True,
            key="source_" + menu
        )

        uploads = []
        folder_paths = []

        if source == "Upload Foto":

            uploads = st.file_uploader(
                "Pilih foto kuning telur asin",
                type=EXTENSIONS,
                accept_multiple_files=True,
                key="upload_" + menu
            )

        else:

            folder = BASE / (
                "Data_Test"
                if testing
                else "Data_Sampel"
            )

            folder_paths = sorted(
                p for p in folder.rglob("*")
                if p.is_file()
                and p.suffix.lower() in c.EXT
            )

            st.info(
                f"{len(folder_paths)} foto ditemukan."
            )

        roi_mode = st.radio(
            "ROI Mode",
            ["Automatic", "Manual"],
            horizontal=True,
            key="roi_" + menu
        )

        rect = None

        if roi_mode == "Manual":

            st.caption(
                "ROI manual digunakan untuk satu foto."
            )

            if len(uploads) == 1:

                st.image(
                    uploads[0].getvalue(),
                    width=300
                )

            elif len(folder_paths) == 1:

                st.image(
                    str(folder_paths[0]),
                    width=300
                )

            x1, x2 = st.slider(
                "Batas Horizontal (%)",
                0, 100, (25, 75),
                key="x_" + menu
            )

            y1, y2 = st.slider(
                "Batas Vertikal (%)",
                0, 100, (25, 75),
                key="y_" + menu
            )

            rect = (x1, y1, x2, y2)

        actual = "Tanpa label"

        if testing:

            actual = st.selectbox(
                "Label Aktual",
                ["Tanpa label"] + LABELS,
                format_func=lambda x:
                    NAMES.get(x, x)
            )

            st.caption(
                "Label aktual harus berasal dari "
                "penilaian independen. Untuk beberapa "
                "foto, pilih label yang sama hanya "
                "jika seluruh foto memang satu kelas."
            )

        run = st.button(
            "Start Classification"
            if testing
            else "Start Image Analysis",
            type="primary",
            key="run_" + menu
        )

    if run:

        st.session_state["results_" + menu] = []
        st.session_state["previews_" + menu] = []

        total = len(uploads) + len(folder_paths)

        if total == 0:

            st.warning("Belum ada foto.")
            st.stop()

        if rect is not None and (
            total != 1
            or x1 == x2
            or y1 == y2
        ):

            st.error(
                "ROI manual membutuhkan satu foto "
                "dan area yang tidak kosong."
            )

            st.stop()

        model = None
        model_version = None

        if testing:

            if not MODEL.exists():
                st.stop()

            try:

                model = joblib.load(MODEL)
                model_version = digest(MODEL)

                if set(model.classes_) != set(LABELS):

                    st.error(
                        "Model belum memiliki tiga kelas."
                    )

                    st.stop()

            except Exception as error:

                st.error(str(error))
                st.stop()

        results = []
        previews = []

        progress = st.progress(0)
        status = st.empty()

        inputs = [
            ("upload", file)
            for file in uploads
        ] + [
            ("folder", path)
            for path in folder_paths
        ]

        for i, (kind, item) in enumerate(inputs):

            output = (
                BASE
                / "Dashboard_Output"
                / uuid.uuid4().hex
            )

            output.mkdir(
                parents=True,
                exist_ok=True
            )

            try:

                if kind == "upload":

                    path = output / Path(item.name).name

                    path.write_bytes(
                        item.getvalue()
                    )

                else:

                    path = item

                status.caption(
                    f"Memproses {i+1}/{total}: "
                    f"{path.name}"
                )

                row = process_image(
                    path,
                    output,
                    rect
                )

                if row is None:

                    st.warning(
                        f"ROI gagal: {path.name}"
                    )

                else:

                    row["ID_Analisis"] = output.name

                    row["Waktu"] = (
                        datetime.now().isoformat(
                            timespec="seconds"
                        )
                    )

                    if kind == "folder":

                        row["Kelompok"] = str(
                            path.parent.relative_to(
                                folder
                            )
                        )

                    if testing:

                        features = pd.DataFrame(
                            [row]
                        )[FEATURES]

                        row["Prediksi"] = (
                            model.predict(features)[0]
                        )

                        row["Label_Aktual"] = (
                            None
                            if actual == "Tanpa label"
                            else actual
                        )

                        row["Versi_Model"] = model_version

                    results.append(row)

                    previews.append(
                        (path, output, row)
                    )

            except Exception as error:

                st.warning(
                    f"{item.name}: {error}"
                )

            progress.progress(
                (i + 1) / total
            )

        status.empty()

        st.session_state[
            "results_" + menu
        ] = results

        st.session_state[
            "previews_" + menu
        ] = previews

        st.session_state[
            "saved_" + menu
        ] = False

    results = st.session_state.get(
        "results_" + menu,
        []
    )

    previews = st.session_state.get(
        "previews_" + menu,
        []
    )

    if results:

        st.success(
            f"{len(results)} citra berhasil diproses."
        )

        # TABEL HASIL DI BAGIAN ATAS

        with st.container(border=True):

            st.subheader(
                "Tabel Hasil Klasifikasi"
                if testing
                else "Tabel Hasil Ekstraksi RGB"
            )

            df = pd.DataFrame(results)

            show_table(
                df,
                "hasil_testing"
                if testing
                else "hasil_ekstraksi",
                key="current_" + menu
            )

            saved = st.session_state.get(
                "saved_" + menu,
                False
            )

            if st.button(
                "Simpan Hasil",
                disabled=saved,
                key="save_" + menu
            ):

                append_data(
                    "dashboard_testing"
                    if testing
                    else "dashboard_ekstraksi",
                    df
                )

                st.session_state[
                    "saved_" + menu
                ] = True

                st.rerun()

            if saved:

                st.success(
                    "Hasil telah disimpan."
                )

        # PREVIEW CITRA

        with st.container(border=True):

            st.subheader(
                "Hasil Pengolahan Citra"
            )

            index = st.selectbox(
                "Pilih Sampel",

                options=list(
                    range(len(previews))
                ),

                format_func=lambda i:
                    f"{i+1}. {previews[i][0].name}",

                key="preview_" + menu
            )

            path, output, row = previews[index]

            show_preview(
                path,
                output,
                row
            )

            if testing:

                prediction = NAMES.get(
                    row["Prediksi"],
                    row["Prediksi"]
                )

                st.subheader(
                    "Hasil Klasifikasi"
                )

                if prediction == "Normal":

                    st.success(prediction)

                elif prediction == "Cukup Normal":

                    st.warning(prediction)

                else:

                    st.error(prediction)

                st.caption(
                    "Prediksi merupakan kelas warna "
                    "berdasarkan dataset training, "
                    "bukan penilaian keamanan pangan."
                )

    # DATA SEBELUMNYA LANGSUNG TERLIHAT

    with st.container(border=True):

        st.subheader(
            "Data Tersimpan"
        )

        if testing:

            previous = load_data(
                "dashboard_testing"
            )

        else:

            previous = pd.concat([
                load_data("hasil_rgb_sampel"),
                load_data("dashboard_ekstraksi")
            ], ignore_index=True)

        show_table(
            previous,
            "data_tersimpan",
            key="previous_" + menu
        )


# =====================================================
# 3. DATASET DAN TRAINING
# =====================================================

elif menu == "Dataset & Training":

    st.title("Dataset & Training")

    cols = st.columns(3)

    for col, label in zip(cols, LABELS):

        col.metric(
            NAMES[label],
            count_images(
                BASE / "Data_Training" / label
            )
        )

    with st.container(border=True):

        st.subheader(
            "Tambahkan Dataset Training"
        )

        label = st.selectbox(
            "Kelas Sampel",
            LABELS,
            format_func=lambda x: NAMES[x]
        )

        files = st.file_uploader(
            "Upload Foto Training",
            type=EXTENSIONS,
            accept_multiple_files=True,
            key="training_upload"
        )

        st.caption(
            "Gunakan label dari penilaian independen, "
            "bukan dari prediksi model yang sama."
        )

        if st.button(
            "Simpan ke Dataset",
            type="primary"
        ):

            if not files:

                st.warning("Belum ada foto.")

            else:

                added = 0

                for file in files:

                    path = (
                        BASE
                        / "Data_Training"
                        / label
                        / Path(file.name).name
                    )

                    if path.exists():

                        st.warning(
                            f"File sudah ada: {path.name}"
                        )

                        continue

                    path.write_bytes(
                        file.getvalue()
                    )

                    added += 1

                if added:

                    st.session_state.pop(
                        "train_rows", None
                    )

                    st.session_state.pop(
                        "train_previews", None
                    )

                    st.session_state[
                        "train_notice"
                    ] = f"{added} foto ditambahkan."

                    st.rerun()

        if "train_notice" in st.session_state:

            st.success(
                st.session_state.pop(
                    "train_notice"
                )
            )

    with st.container(border=True):

        st.subheader(
            "Ekstraksi Dataset Training"
        )

        if st.button(
            "Scan Dataset Training",
            type="primary"
        ):

            files = []

            for label in LABELS:

                folder = (
                    BASE / "Data_Training" / label
                )

                for path in sorted(folder.rglob("*")):

                    if (
                        path.is_file()
                        and path.suffix.lower() in c.EXT
                    ):

                        files.append(
                            (label, path)
                        )

            rows = []
            previews = []
            seen = {}
            conflicts = set()

            if not files:

                st.warning(
                    "Dataset training masih kosong."
                )

            else:

                progress = st.progress(0)

                for i, (label, path) in enumerate(files):

                    try:

                        file_id = digest(path)

                        if file_id in seen:

                            if seen[file_id] != label:

                                conflicts.add(file_id)

                                st.error(
                                    "Foto identik memiliki "
                                    f"label berbeda: {path.name}"
                                )

                            else:

                                st.warning(
                                    f"Duplikat: {path.name}"
                                )

                        else:

                            seen[file_id] = label

                            relative = (
                                path.parent.relative_to(
                                    BASE
                                    / "Data_Training"
                                    / label
                                )
                            )

                            output = (
                                BASE
                                / "ROI_Training"
                                / label
                                / relative
                            )

                            row = process_image(
                                path,
                                output
                            )

                            if row is not None:

                                row["Label"] = label

                                row["Path_Sumber"] = str(
                                    path.relative_to(BASE)
                                )

                                rows.append(row)

                                previews.append((
                                    path,
                                    output,
                                    row
                                ))

                            else:

                                st.warning(
                                    f"ROI gagal: {path.name}"
                                )

                    except Exception as error:

                        st.warning(
                            f"{path.name}: {error}"
                        )

                    progress.progress(
                        (i+1) / len(files)
                    )

            rows = [
                row for row in rows
                if row["Hash_Citra"] not in conflicts
            ]

            previews = [
                item for item in previews
                if item[2]["Hash_Citra"] not in conflicts
            ]

            st.session_state["train_rows"] = rows
            st.session_state["train_previews"] = previews
            st.session_state["train_conflicts"] = bool(
                conflicts
            )

    df = pd.DataFrame(
        st.session_state.get(
            "train_rows",
            []
        )
    )

    if not df.empty:

        with st.container(border=True):

            st.subheader(
                "Tabel Dataset RGB"
            )

            show_table(
                df,
                "dataset_review"
            )

            previews = st.session_state.get(
                "train_previews",
                []
            )

            if previews:

                index = st.selectbox(
                    "Review ROI Training",
                    list(range(len(previews))),
                    format_func=lambda i:
                        previews[i][0].name
                )

                path, output, row = previews[index]

                scan_path = output / (
                    "Scan_" + path.name + ".png"
                )

                if scan_path.exists():

                    st.image(
                        str(scan_path),
                        width=400
                    )

            counts = (
                df["Label"]
                .value_counts()
                .reindex(
                    LABELS,
                    fill_value=0
                )
            )

            st.subheader(
                "Jumlah Data Training Valid"
            )

            cols = st.columns(3)

            for col, label in zip(cols, LABELS):

                col.metric(
                    NAMES[label],
                    int(counts[label])
                )

            confirm = st.checkbox(
                "ROI dan label telah diperiksa. "
                "Sampel training berbeda dari testing."
            )

            conflicts = st.session_state.get(
                "train_conflicts",
                False
            )

            if conflicts:

                st.error(
                    "Perbaiki konflik label pada folder "
                    "training, kemudian scan ulang."
                )

            if st.button(
                "Start Training KNN",
                type="primary",
                disabled=not confirm or conflicts
            ):

                if counts.min() < 3:

                    st.error(
                        "Minimal teknis tiga foto valid "
                        "pada setiap kelas."
                    )

                else:

                    model = Pipeline([

                        (
                            "scaler",
                            StandardScaler()
                        ),

                        (
                            "knn",
                            KNeighborsClassifier(
                                n_neighbors=3,
                                metric="euclidean"
                            )
                        )

                    ])

                    model.fit(
                        df[FEATURES],
                        df["Label"]
                    )

                    joblib.dump(
                        model,
                        MODEL
                    )

                    save_data(
                        "dataset_rgb",
                        df
                    )

                    version = digest(MODEL)

                    df.to_csv(
                        BASE / (
                            "training_"
                            + version
                            + ".csv"
                        ),
                        index=False
                    )

                    st.success(
                        "Training KNN berhasil."
                    )

        with st.container(border=True):

            st.subheader(
                "Statistik RGB Setiap Kelas"
            )

            stats = (
                df.groupby("Label")[FEATURES]
                .agg([
                    "min",
                    "max",
                    "mean",
                    "std"
                ])
                .round(4)
            )

            stats.columns = [
                "_".join(col)
                for col in stats.columns
            ]

            stats = stats.reset_index()

            show_table(
                stats,
                "statistik_rgb_training"
            )

            st.caption(
                "Rentang RGB merupakan statistik "
                "empiris dataset, bukan standar "
                "warna universal."
            )

    with st.container(border=True):

        st.subheader(
            "Dataset Training Tersimpan"
        )

        show_table(
            load_data("dataset_rgb"),
            "dataset_rgb",
            key="saved_training"
        )


# =====================================================
# 4. VALIDASI RGB
# =====================================================

elif menu == "Validasi RGB":

    st.title("Validasi RGB")

    st.caption(
        "Perbandingan hasil RGB program "
        "dengan metode pembanding."
    )

    with st.container(border=True):

        sample = st.text_input(
            "Nama Sampel"
        )

        method = st.text_input(
            "Metode Pembanding",
            value="Average Color"
        )

        st.caption(
            "Pastikan kedua metode menggunakan "
            "piksel ROI yang sama."
        )

        rows = []

        for channel in FEATURES:

            st.markdown(
                f"**Kanal {channel}**"
            )

            left, right = st.columns(2)

            program = left.number_input(
                f"{channel} Program",
                min_value=0.0,
                max_value=255.0,
                value=None,
                step=0.01,
                format="%.4f"
            )

            reference = right.number_input(
                f"{channel} Pembanding",
                min_value=0.0,
                max_value=255.0,
                value=None,
                step=0.01,
                format="%.4f"
            )

            if (
                program is not None
                and reference is not None
            ):

                error = abs(
                    program - reference
                )

                percentage = (
                    error / reference * 100
                    if reference != 0
                    else None
                )

                rows.append({

                    "Sampel": sample,

                    "Metode": method,

                    "Kanal": channel,

                    "RGB_Program": program,

                    "RGB_Pembanding": reference,

                    "Error_Absolut": error,

                    "Error_Persen": percentage
                })

    if len(rows) == 3:

        df = pd.DataFrame(rows)

        with st.container(border=True):

            st.subheader(
                "Tabel Hasil Validasi"
            )

            show_table(
                df,
                "validasi_rgb"
            )

            errors = df[
                "Error_Persen"
            ].dropna()

            left, right = st.columns(2)

            left.metric(
                "Mean Absolute Error",
                f"{df['Error_Absolut'].mean():.4f}"
            )

            right.metric(
                "Mean Percentage Error",
                f"{errors.mean():.2f}%"
                if len(errors)
                else "N/A"
            )

            st.caption(
                "Error persen tidak terdefinisi "
                "jika nilai pembanding nol."
            )

            if st.button(
                "Simpan Validasi",
                type="primary",
                disabled=not sample.strip()
            ):

                append_data(
                    "dashboard_validasi",
                    df
                )

                st.success(
                    "Validasi berhasil disimpan."
                )

    with st.container(border=True):

        st.subheader(
            "Data Validasi Tersimpan"
        )

        show_table(
            load_data("dashboard_validasi"),
            "riwayat_validasi"
        )


# =====================================================
# 5. EVALUASI KNN
# =====================================================

elif menu == "Evaluasi":

    st.title("Evaluasi KNN")

    df = load_data(
        "dashboard_testing"
    )

    required = {
        "Label_Aktual",
        "Prediksi",
        "Versi_Model"
    }

    if df.empty or not required.issubset(df.columns):

        st.info(
            "Belum ada hasil pengujian "
            "dengan label aktual."
        )

    else:

        df = df.dropna(
            subset=list(required)
        )

        df = df[
            df["Label_Aktual"].isin(LABELS)
            & df["Prediksi"].isin(LABELS)
        ]

        if df.empty:

            st.info(
                "Belum ada data evaluasi yang valid."
            )

        else:

            versions = (
                df["Versi_Model"]
                .astype(str)
                .unique()
                .tolist()
            )

            version = st.selectbox(
                "Versi Model",
                versions,
                format_func=lambda x: x[:16]
            )

            df = df[
                df["Versi_Model"].astype(str)
                == version
            ].copy()

            training_path = BASE / (
                "training_" + version + ".csv"
            )

            if (
                training_path.exists()
                and "Hash_Citra" in df.columns
            ):

                train_df = pd.read_csv(
                    training_path
                )

                if "Hash_Citra" in train_df.columns:

                    before = len(df)

                    df = df[
                        ~df["Hash_Citra"].isin(
                            train_df["Hash_Citra"]
                        )
                    ]

                    excluded = before - len(df)

                    if excluded:

                        st.warning(
                            f"{excluded} foto identik "
                            "dengan training dikeluarkan."
                        )

            else:

                st.warning(
                    "Riwayat training tidak tersedia. "
                    "Periksa pemisahan data secara manual."
                )

            if "Hash_Citra" in df.columns:

                known = df[
                    df["Hash_Citra"].notna()
                ].drop_duplicates(
                    subset=["Hash_Citra"]
                )

                unknown = df[
                    df["Hash_Citra"].isna()
                ]

                df = pd.concat(
                    [known, unknown],
                    ignore_index=True
                )

            if df.empty:

                st.warning(
                    "Tidak ada data uji yang valid."
                )

                st.stop()

            actual = df["Label_Aktual"]
            predicted = df["Prediksi"]

            accuracy = accuracy_score(
                actual,
                predicted
            )

            report = classification_report(
                actual,
                predicted,
                labels=LABELS,
                target_names=[
                    NAMES[label]
                    for label in LABELS
                ],
                output_dict=True,
                zero_division=0
            )

            cols = st.columns(4)

            cols[0].metric(
                "Accuracy",
                f"{accuracy * 100:.2f}%"
            )

            cols[1].metric(
                "Precision Macro",
                f"{report['macro avg']['precision']*100:.2f}%"
            )

            cols[2].metric(
                "Recall Macro",
                f"{report['macro avg']['recall']*100:.2f}%"
            )

            cols[3].metric(
                "F1-Score Macro",
                f"{report['macro avg']['f1-score']*100:.2f}%"
            )

            with st.container(border=True):

                st.subheader(
                    "Confusion Matrix"
                )

                matrix = confusion_matrix(
                    actual,
                    predicted,
                    labels=LABELS
                )

                matrix_df = pd.DataFrame(
                    matrix,
                    index=[
                        NAMES[label]
                        for label in LABELS
                    ],
                    columns=[
                        NAMES[label]
                        for label in LABELS
                    ]
                )

                matrix_df.index.name = "Aktual"

                st.caption(
                    "Baris: Aktual | Kolom: Prediksi"
                )

                st.dataframe(
                    matrix_df.style.background_gradient(
                        cmap="GnBu",
                        axis=None
                    ),
                    use_container_width=True
                )

                st.download_button(
                    "Unduh Confusion Matrix",
                    excel_bytes(
                        matrix_df.reset_index()
                    ),
                    file_name="confusion_matrix.xlsx",
                    key="matrix_download"
                )

            with st.container(border=True):

                st.subheader(
                    "Classification Report"
                )

                report_df = (
                    pd.DataFrame(report)
                    .T
                    .reset_index()
                    .rename(
                        columns={"index": "Kelas"}
                    )
                )

                show_table(
                    report_df,
                    "evaluasi_knn"
                )

            with st.container(border=True):

                st.subheader(
                    "Tabel Data Pengujian"
                )

                show_table(
                    df,
                    "data_evaluasi"
                )

            if set(actual) != set(LABELS):

                st.warning(
                    "Belum semua kelas terwakili "
                    "pada data pengujian."
                )

            st.caption(
                "Pemeriksaan hash hanya mendeteksi "
                "file identik. Pastikan foto berbeda "
                "dari telur yang sama tidak masuk "
                "ke training dan testing sekaligus."
            )


# =====================================================
# 6. RIWAYAT
# =====================================================

elif menu == "Riwayat":

    st.title("Riwayat Data")

    reports = {

        "Ekstraksi RGB Awal":
            "hasil_rgb_sampel",

        "Ekstraksi RGB Dashboard":
            "dashboard_ekstraksi",

        "Dataset Training":
            "dataset_rgb",

        "Testing KNN":
            "dashboard_testing",

        "Testing Sebelumnya":
            "hasil_uji",

        "Validasi RGB":
            "dashboard_validasi"
    }

    selected = st.selectbox(
        "Pilih Jenis Data",
        list(reports.keys())
    )

    with st.container(border=True):

        st.subheader(selected)

        filename = reports[selected]

        st.caption(
            filename + ".xlsx"
        )

        df = load_data(filename)

        if not df.empty:

            search = st.text_input(
                "Cari Data",
                placeholder="Masukkan nama sampel..."
            )

            if search:

                mask = df.astype(str).apply(
                    lambda col: col.str.contains(
                        search,
                        case=False,
                        regex=False,
                        na=False
                    )
                ).any(axis=1)

                df = df[mask]

        show_table(
            df,
            filename,
            key="history_" + filename
        )


# =====================================================
# FOOTER
# =====================================================

html("""
<div class="ev-footer">
    © 2026 IONOVA · EggVision
</div>
""")
