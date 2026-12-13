# Hotel Booking Demand — Exploratory Data Analysis & Cancellation Risk Modeling

Proyek analisis data *end-to-end* untuk studi kasus **"From Data to Insight: Exploratory Data Analysis for Decision Making"** menggunakan kerangka kerja **CRISP-DM**. Proyek ini mencakup landasan teori, *data wrangling* (*gathering*, *assessing*, *cleaning*), *Exploratory Data Analysis* (EDA), visualisasi eksplanatori, pemodelan **Machine Learning** pra-kedatangan (bebas *data leakage*) untuk memperkuat insight, serta **dashboard interaktif Streamlit**.

- **Penyusun:** Alfanzo Galih Arbi Permadi
- **Live Streamlit Dashboard:** [hotel-booking-demand-eda-alfanzo.streamlit.app](https://hotel-booking-demand-eda-alfanzo.streamlit.app)
- **Google Colab (Live):** [ML_Alfanzo Galih Arbi Permadi.ipynb](https://colab.research.google.com/drive/1BsakQD0WR2QbHlc6QAxmCl6BXBQCnJKb)
- **Notebook Utama:** [`ML_Alfanzo Galih Arbi Permadi.ipynb`](./ML_Alfanzo%20Galih%20Arbi%20Permadi.ipynb) (tersedia juga salinan [`notebook.ipynb`](./notebook.ipynb))
- **Dashboard Interaktif:** [`dashboard.py`](./dashboard.py)

---

## Dataset yang Digunakan

- **Nama Dataset:** [Hotel Booking Demand (Kaggle — Jesse Mostipak / Antonio, Almeida & Nunes, 2019)](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand)
- **Cakupan Data:** Histori pemesanan dari dua properti hotel di Portugal (**City Hotel** di Lisbon dan **Resort Hotel** di Algarve) pada periode kedatangan **Juli 2015 – Agustus 2017**.
- **Ukuran Data:**
  - Data mentah: **119.390 baris × 32 kolom**
  - Data bersih (setelah penanganan *missing values*, penghapusan 31.994 duplikat identik, 166 baris 0 tamu, 2 anomali ADR, dan standardisasi kategori `meal`): **87.228 baris unik × 39 kolom** (termasuk 7 fitur turunan).

---

## Struktur Repositori

```text
.
├── ML_Alfanzo Galih Arbi Permadi.ipynb   # Notebook analisis lengkap (Colab-ready)
├── notebook.ipynb                        # Salinan notebook sesuai nama template
├── dashboard.py                          # Aplikasi dashboard interaktif Streamlit
├── requirements.txt                      # Daftar seluruh library Python
├── README.md                             # Dokumentasi proyek
└── outputs/
    └── figures/                          # Visualisasi hasil analisis & screenshot dashboard
```

---

## Cara Menjalankan Proyek

### 1. Menjalankan Notebook di Google Colab (Direkomendasikan)
1. Buka [Google Colab](https://colab.research.google.com/).
2. Pilih **File → Upload notebook**, lalu unggah file `ML_Alfanzo Galih Arbi Permadi.ipynb` (atau `notebook.ipynb`).
3. Klik **Runtime → Run all** (`Ctrl + F9`). Dataset akan diunduh otomatis (melalui KaggleHub / mirror publik) tanpa memerlukan konfigurasi manual.

### 2. Menjalankan Notebook & Dashboard di Local Environment
Pastikan Python 3.9+ telah terpasang, lalu jalankan perintah berikut di terminal:

```bash
# 1. Clone repositori
git clone https://github.com/Alfanzo765/hotel-booking-demand-eda.git
cd hotel-booking-demand-eda

# 2. (Opsional) Buat dan aktifkan virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

# 3. Instal seluruh dependensi
pip install -r requirements.txt

# 4. Jalankan Dashboard Streamlit
streamlit run dashboard.py
```

Dashboard akan otomatis terbuka pada `http://localhost:8501`.

---

## Ringkasan Insight Hasil Analisis

1. **Skala Pembatalan & Dampak Finansial:**
   - Dari **87.228** pemesanan unik, sebesar **27,52%** (**24.008** pesanan) dibatalkan, yang merepresentasikan potensi pendapatan hilang sebesar **€11,48 juta** (~33,3% dari nilai reservasi kotor).
2. **Tren Musiman & Perbedaan City vs Resort Hotel:**
   - **City Hotel** mendominasi volume (**61,07%**) namun mencatat tingkat pembatalan lebih tinggi (**30,10%**) dibandingkan **Resort Hotel** (**23,48%**).
   - Volume pemesanan dan tingkat pembatalan memuncak bersamaan pada musim panas **Juli–Agustus** (hingga 11.242 pesanan/bulan dan **32,22%** pembatalan), sementara musim dingin (**November–Januari**) mencatat permintaan sekaligus pembatalan terendah (**21,15%–22,13%**).
3. **Faktor Utama Pendorong Pembatalan:**
   - ***Lead time* panjang:** Risiko batal melonjak **4,7×** dari **8,42%** (`0–7 hari`) menjadi **39,74%** (`>180 hari`).
   - **Saluran `Online TA`:** Menguasai **59,10%** pangsa pasar dengan tingkat pembatalan tertinggi di antara segmen utama (**35,38%**), jauh melampaui `Direct` (**14,75%**) dan `Corporate` (**12,12%**).
   - **Permintaan Khusus (`total_of_special_requests`):** Berhubungan terbalik kuat dengan pembatalan—turun dari **33,25%** (0 permintaan) hingga **5,56%** (5 permintaan).
4. **Dinamika Tarif Harian (ADR) & Negara Asal:**
   - Tarif **Resort Hotel** sangat musiman (melonjak **3,84×** dari **€48,87** di November menjadi **€187,57** di Agustus), sedangkan **City Hotel** jauh lebih stabil sepanjang tahun (**€85,27–€128,06**).
   - Tamu domestik **Portugal (PRT)** mendominasi (**31,36%**) namun memiliki tingkat pembatalan tinggi (**35,76%**), berbeda dengan pasar **Inggris, Prancis, Jerman, dan Belanda** (<20%).
5. **Validasi & Segmentasi Risiko dengan Machine Learning:**
   - Model **Random Forest Classifier** (hanya fitur pra-kedatangan, bebas *data leakage*) mencapai **Accuracy 80,80%** dan **ROC-AUC 0,8436** (mengungguli *baseline* Logistic Regression dengan ROC-AUC 0,8004).
   - Pengelompokan probabilitas prediksi menjadi **4 Tier Risiko** terkalibrasi tajam pada data uji: **Rendah (8,65% batal aktual)**, **Sedang (34,39%)**, **Tinggi (69,73%)**, hingga **Sangat Tinggi (99,11%)**.

---

## Screenshot Dashboard Streamlit

![Streamlit Dashboard](outputs/figures/dashboard_screenshot.png)
