# OPTIMA — MLFCP Production Intelligence
Dashboard Streamlit untuk proyek Teknik Optimasi. Enam halaman, tiga workbook asli, solver PuLP/HiGHS. Nilai moneter mengikuti satuan dataset.

## Jalankan di Windows PowerShell
Buka folder OPTIMA di VS Code, lalu terminal:
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```
Jika Python 3.11 belum terpasang, instal Python 3.11 atau 3.12 dan sesuaikan perintah. Tidak perlu Google Colab.

## Custom UI
- config.py: nama, tagline, warna grafik, font, label menu (pertahankan urutan enam menu).
- styles.css: hero, sidebar, kartu KPI, radius, padding. Warna CSS diambil dari config.py melalui CSS variables.
- .streamlit/config.toml: tema widget native. Samakan warna dengan config.py.
- app.py: hero(), chart(), show_det(), main() mengatur layout, grafik, dan isi halaman. st.columns(2) membagi layout menjadi dua kolom. Ubah judul, teks, dan posisi komponen di main().
- models.py, stochastic.py, robust.py: logika matematika. Jangan ubah tanpa validasi.

## Deploy publik
1. Buat repository GitHub baru. Pastikan lisensi workbook memperbolehkan publikasi ulang sebelum upload. Jika tidak, gunakan sumber data dengan izin yang sesuai.
2. Upload isi folder OPTIMA (bukan ZIP); sertakan folder data dan .streamlit. Jangan upload .venv atau __pycache__.
3. Masuk https://share.streamlit.io/ dengan GitHub, pilih Create app, repository, branch main, main file app.py. Pilih Python 3.11/3.12 jika tersedia.
4. Deploy, periksa log, dan salin URL aplikasi yang diberikan. Atur visibility publik sesuai pilihan akun.

## Validasi
Bandingkan baseline dengan notebook: initial 128727.5217, optimal 228874.421275, 3750 unit. SAA menggunakan nested 2000 training draws dan 50000 validation draws dengan seed asli. Batas waktu SAA 120 detik (notebook 300); hasil nonoptimal tidak ditampilkan sebagai optimal. MC memakai seed yang dapat diubah. Sensitivitas menampilkan 60 perturbasi dan 15 titik baseline. Dashboard tidak mengimplementasikan wait-and-see atau audit workbook lengkap dari notebook. Biaya perusahaan 50000 mengikuti baseline asli. Perubahan simultan pada halaman deterministik merupakan fitur tambahan, berbeda dari OAT.

Status pengujian: sintaks Python dan pembacaan parameter workbook diperiksa. Streamlit/PuLP/HiGHS belum dapat diinstal di lingkungan pembuatan karena jaringan paket tidak tersedia. Uji solver dan UI pada komputer lokal sebelum deployment. Tidak ada URL publik yang sudah dibuat.
