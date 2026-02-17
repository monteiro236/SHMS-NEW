import numpy as np
import pandas as pd
import streamlit as st
from io import StringIO


# =========================
# Kalman Filter 1D
# =========================
class Kalman1D:
    def __init__(self, q=0.01, r=0.1, x0=0.0, p0=1.0):
        self.q = float(q)
        self.r = float(r)
        self.x = float(x0)
        self.p = float(p0)

    def update(self, z):
        self.p = self.p + self.q
        k = self.p / (self.p + self.r)
        self.x = self.x + k * (float(z) - self.x)
        self.p = (1 - k) * self.p
        return self.x


def rolling_rms(x: np.ndarray, win: int):
    s = pd.Series(x)
    return np.sqrt((s**2).rolling(win, min_periods=1).mean()).to_numpy()


def classify(pitch_kf, roll_kf, vib_rms,
             thr_pitch_w, thr_pitch_b,
             thr_roll_w, thr_roll_b,
             thr_vib_w, thr_vib_b):
    if (abs(pitch_kf) >= thr_pitch_b) or (abs(roll_kf) >= thr_roll_b) or (vib_rms >= thr_vib_b):
        return "BAHAYA"
    if (abs(pitch_kf) >= thr_pitch_w) or (abs(roll_kf) >= thr_roll_w) or (vib_rms >= thr_vib_w):
        return "WASPADA"
    return "NORMAL"


def parse_pasted_text(raw_text: str) -> pd.DataFrame:
    """
    Menerima input tempel dari user.
    Mendukung dua format:
    A) CSV dengan header: Waktu,Pitch,Roll,Acc_X,Acc_Y,Acc_Z
    B) Tanpa header: 20:39:41.248 4.87 -27.65 -0.08 -0.46 0.88
       (dipisah spasi atau tab)
    """
    text = raw_text.strip()
    if not text:
        return pd.DataFrame()

    # Normalisasi pemisah: jika pakai tab/spasi jadi koma (untuk kasus tanpa header)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return pd.DataFrame()

    # Jika baris pertama mengandung "Waktu" -> anggap sudah CSV ber-header
    if "Waktu" in lines[0] and "Pitch" in lines[0]:
        csv_data = "\n".join(lines)
        return pd.read_csv(StringIO(csv_data))

    # Kalau tidak ada header: asumsikan 6 kolom, pisah spasi/tab/koma campur
    normalized = []
    for ln in lines:
        # ganti tab jadi spasi
        ln = ln.replace("\t", " ").strip()
        # kalau user pakai koma, biarkan
        # kalau pakai spasi, ubah ke koma
        if "," not in ln:
            parts = [p for p in ln.split(" ") if p]
            if len(parts) >= 6:
                ln = ",".join(parts[:6])
        normalized.append(ln)

    csv_data = "Waktu,Pitch,Roll,Acc_X,Acc_Y,Acc_Z\n" + "\n".join(normalized)
    return pd.read_csv(StringIO(csv_data))


def validate_and_clean(df: pd.DataFrame) -> pd.DataFrame:
    df.columns = [c.strip() for c in df.columns]
    required = ["Waktu", "Pitch", "Roll", "Acc_X", "Acc_Y", "Acc_Z"]
    for col in required:
        if col not in df.columns:
            raise ValueError(f"Kolom '{col}' tidak ditemukan. Wajib ada: {', '.join(required)}")

    for col in ["Pitch", "Roll", "Acc_X", "Acc_Y", "Acc_Z"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["Pitch", "Roll", "Acc_X", "Acc_Y", "Acc_Z"]).copy()
    df["Index"] = np.arange(len(df))
    return df


# =========================
# UI
# =========================
st.set_page_config(page_title="SHM IoT Dashboard", layout="wide")
st.title("IoT Structural Health Monitoring Dashboard")
st.caption("Input (Upload / Paste) • Kalman Filter • Threshold • Statistik • Grafik")

# Sidebar settings
st.sidebar.header("Kalman Filter")
q = st.sidebar.number_input("Q", min_value=0.000001, value=0.01, step=0.01, format="%.6f")
r = st.sidebar.number_input("R", min_value=0.000001, value=0.10, step=0.05, format="%.6f")

st.sidebar.header("Vibration (RMS)")
win = st.sidebar.slider("RMS Window Size", 1, 200, 5)

st.sidebar.header("Threshold")
thr_pitch_w = st.sidebar.number_input("|Pitch| Warning (deg)", value=5.0, step=1.0)
thr_pitch_b = st.sidebar.number_input("|Pitch| Danger (deg)", value=10.0, step=1.0)
thr_roll_w  = st.sidebar.number_input("|Roll| Warning (deg)", value=10.0, step=1.0)
thr_roll_b  = st.sidebar.number_input("|Roll| Danger (deg)", value=25.0, step=1.0)
thr_vib_w   = st.sidebar.number_input("Vibration RMS Warning (g)", value=0.20, step=0.05, format="%.2f")
thr_vib_b   = st.sidebar.number_input("Vibration RMS Danger (g)", value=0.35, step=0.05, format="%.2f")

# =========================
# Input mode
# =========================
st.markdown("## Input Data")
mode = st.radio("Pilih metode input:", ["Upload CSV", "Paste/Ketik Data"], horizontal=True)

df = None

if mode == "Upload CSV":
    uploaded = st.file_uploader("Upload file CSV", type=["csv"])
    if uploaded is not None:
        try:
            df = pd.read_csv(uploaded)
        except Exception as e:
            st.error(f"Gagal membaca CSV: {e}")
else:
    st.write("Tempel data dari Serial Monitor atau teks tabel di sini.")
    st.caption("Boleh pakai format CSV berheader atau 6 kolom tanpa header (dipisah spasi/tab).")

    sample = """Waktu,Pitch,Roll,Acc_X,Acc_Y,Acc_Z
20:39:41.248,4.87,-27.65,-0.08,-0.46,0.88
20:39:41.708,0.86,-21.84,-0.02,-0.42,1.04
"""
    raw_text = st.text_area("Paste data di sini", height=200, value=sample)

    if st.button("Proses Data"):
        try:
            df = parse_pasted_text(raw_text)
        except Exception as e:
            st.error(f"Gagal parse teks: {e}")

if df is None:
    st.info("Masukkan data dulu (Upload atau Paste), lalu dashboard akan muncul.")
    st.stop()

# =========================
# Clean data
# =========================
try:
    df = validate_and_clean(df)
except Exception as e:
    st.error(str(e))
    st.stop()

# =========================
# Processing
# =========================
df["Acc_Mag"] = np.sqrt(df["Acc_X"]**2 + df["Acc_Y"]**2 + df["Acc_Z"]**2)

kf_pitch = Kalman1D(q=q, r=r, x0=float(df["Pitch"].iloc[0]))
kf_roll  = Kalman1D(q=q, r=r, x0=float(df["Roll"].iloc[0]))
kf_mag   = Kalman1D(q=q, r=r, x0=float(df["Acc_Mag"].iloc[0]))

df["Pitch_KF"] = [kf_pitch.update(v) for v in df["Pitch"].to_numpy()]
df["Roll_KF"]  = [kf_roll.update(v) for v in df["Roll"].to_numpy()]
df["Acc_Mag_KF"] = [kf_mag.update(v) for v in df["Acc_Mag"].to_numpy()]

df["Vib_RMS"] = rolling_rms(df["Acc_Mag_KF"].to_numpy(), win=win)

df["Status"] = [
    classify(p, ro, v,
             thr_pitch_w, thr_pitch_b,
             thr_roll_w, thr_roll_b,
             thr_vib_w, thr_vib_b)
    for p, ro, v in zip(df["Pitch_KF"], df["Roll_KF"], df["Vib_RMS"])
]

# =========================
# Summary
# =========================
st.markdown("## Overview")
normal_count = int((df["Status"] == "NORMAL").sum())
warn_count   = int((df["Status"] == "WASPADA").sum())
danger_count = int((df["Status"] == "BAHAYA").sum())

c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Samples", len(df))
c2.metric("Normal", normal_count)
c3.metric("Warning", warn_count)
c4.metric("Danger", danger_count)

last = df.iloc[-1]
if last["Status"] == "NORMAL":
    st.success("Current Status: NORMAL")
elif last["Status"] == "WASPADA":
    st.warning("Current Status: WARNING")
else:
    st.error("Current Status: DANGER")

st.write(
    f"Latest → Time: `{last['Waktu']}` | "
    f"Pitch(KF): **{last['Pitch_KF']:.2f}°** | "
    f"Roll(KF): **{last['Roll_KF']:.2f}°** | "
    f"Vibration RMS: **{last['Vib_RMS']:.3f} g**"
)

# =========================
# Tabs
# =========================
tab1, tab2, tab3, tab4 = st.tabs(["Trend", "Statistics", "Threshold Rules", "Data Table"])

with tab1:
    st.subheader("Pitch & Roll (Raw vs Filtered)")
    st.line_chart(df.set_index("Index")[["Pitch", "Pitch_KF", "Roll", "Roll_KF"]])

    st.subheader("Vibration (Magnitude & RMS)")
    st.line_chart(df.set_index("Index")[["Acc_Mag_KF", "Vib_RMS"]])

with tab2:
    st.subheader("Statistical Metrics (mean, std, min, max)")
    cols = ["Pitch", "Pitch_KF", "Roll", "Roll_KF", "Acc_Mag", "Acc_Mag_KF", "Vib_RMS"]
    st.dataframe(df[cols].agg(["mean", "std", "min", "max"]).T, use_container_width=True)

    raw_std = float(df["Acc_Mag"].std()) if len(df) > 1 else 0.0
    kf_std  = float(df["Acc_Mag_KF"].std()) if len(df) > 1 else 0.0
    st.write(f"Noise indicator (Std Dev Acc_Mag): raw={raw_std:.5f}, filtered={kf_std:.5f}")

with tab3:
    st.subheader("Decision Rules")
    st.code(
        f"""DANGER  if |Pitch| ≥ {thr_pitch_b} OR |Roll| ≥ {thr_roll_b} OR Vib_RMS ≥ {thr_vib_b}
WARNING if |Pitch| ≥ {thr_pitch_w} OR |Roll| ≥ {thr_roll_w} OR Vib_RMS ≥ {thr_vib_w}
NORMAL  otherwise""",
        language="text"
    )

with tab4:
    st.subheader("Processed Data")
    st.dataframe(df[[
        "Waktu", "Pitch", "Pitch_KF",
        "Roll", "Roll_KF",
        "Acc_X", "Acc_Y", "Acc_Z",
        "Acc_Mag_KF", "Vib_RMS",
        "Status"
    ]], use_container_width=True)
