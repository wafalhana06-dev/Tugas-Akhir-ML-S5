# **Sistem Prediksi Performa & Kelas Nilai Siswa (Students Performance Prediction)**

Dokumen Spesifikasi Teknik & Rencana Pengembangan Model Machine Learning Berbasis Web

# **Pendahuluan & Ringkasan Solusi**

Solusi terbaik yang sangat relevan dengan kebutuhan akademis lingkungan kampus sekaligus efisien dalam menghasilkan model Machine Learning berakurasi tinggi (di atas 90%) adalah **Sistem Prediksi Performa & Kelas Nilai Siswa**.

Dengan memanfaatkan satu dataset publik utama dari Kaggle, sistem ini dirancang untuk memprediksi tingkat keberhasilan akademis siswa berdasarkan kebiasaan belajar dan faktor pendukung harian. Proyek ini sangat ideal untuk diimplementasikan sebagai aplikasi web interaktif, proposal tugas akhir, maupun demonstrasi sistem cerdas prediktif.

# **1\. Keunggulan Utama Topik**

Mengapa topik ini menjadi pilihan paling optimal untuk dikembangkan?

1) **Input Fitur Sangat Masuk Akal untuk Form Web**  
   Penguji, dosen, atau pengguna yang mencoba aplikasi web tidak perlu menginput puluhan variabel yang rumit. Cukup memasukkan 6 hingga 8 parameter utama (seperti jam belajar mingguan, jumlah absensi, dukungan orang tua, dan status bimbingan belajar), hasil prediksi predikat nilai langsung keluar secara instan.  
2) **Akurasi Tinggi & Performa Stabil**  
   Dataset memiliki korelasi matematis yang kuat serta kualitas data yang bersih (minim nilai yang hilang / *missing values*). Algoritma standar seperti *Random Forest* atau *Gradient Boosting* (*XGBoost*) dapat dengan mudah mencapai tingkat akurasi **90% – 95%** tanpa memerlukan proses *hyperparameter tuning* yang kompleks.  
3) **Output Visual yang Menarik & Informatif**  
   Selain menampilkan hasil akhir kategori predikat nilai (Grade A, B, C, D, atau F), antarmuka web dapat menyajikan distribusi probabilitas untuk setiap kelas nilai menggunakan grafik batang interaktif yang intuitif.

# **2\. Spesifikasi Dataset**

Proyek ini mengacu pada dataset publik terverifikasi dengan rincian sebagai berikut:

1) **Nama Dataset:** Students Performance Dataset (oleh Rabie El Kharoua)  
2) **Sumber & URL:** [kaggle.com/datasets/rabieelkharoua/students-performance-dataset](https://kaggle.com/datasets/rabieelkharoua/students-performance-dataset)  
3) **Ukuran Data:** 2.392 baris data siswa (rekam medis akademis)

# **3\. Daftar Fitur (Kolom) & Target Prediksi**

Berikut adalah variabel-variabel yang digunakan sebagai input untuk pelatihan model machine learning dan form antarmuka web:

| Nama Kolom | Jenis Fitur | Rentang Nilai / Kategori | Keterangan Deskriptif |
| :---- | :---- | :---- | :---- |
| **StudyTimeWeekly** | Input (Numerik) | 0 – 20 Jam | Alokasi waktu belajar mandiri per minggu |
| **Absences** | Input (Numerik) | 0 – 30 Kali | Jumlah ketidakhadiran/bolos selama semester |
| **Tutoring** | Input (Kategorikal) | 0 \= Tidak, 1 \= Ya | Keikutsertaan dalam bimbingan belajar/les |
| **ParentalSupport** | Input (Kategorikal) | 0 (Tidak Ada) s.d. 4 (Sangat Tinggi) | Tingkat keterlibatan & dukungan orang tua |
| **ParentalEducation** | Input (Kategorikal) | 0 s.d. 4 | Tingkat pendidikan terakhir orang tua |
| **Extracurricular** | Input (Kategorikal) | 0 \= Tidak, 1 \= Ya | Keaktifan dalam kegiatan ekstrakurikuler |
| **GradeClass** | Target (Output) | 0 \= A, 1 \= B, 2 \= C, 3 \= D, 4 \= F | Klasifikasi nilai akhir yang diprediksi |

## **Catatan Penting Pemrosesan Data**

**Perhatian Khusus Saat Melatih Model:**  
Kolom `StudentID` dan `GPA` **wajib dihapus (drop)** dari kumpulan fitur input (\$X\$) sebelum proses *training*.Hal ini dikarenakan target `GradeClass` merupakan turunan langsung dari nilai `GPA`. Jika `GPA` tetap dimasukkan ke dalam input, model hanya akan "mencontek" hubungan langsung tersebut dan gagal mempelajari pengaruh kebiasaan belajar siswa secara objektif.

# **4\. Alur Teknis Pembuatan Sistem**

gunakan kode   
Proses pengembangan dibagi menjadi dua tahapan utama yang ringkas dan terstruktur:

## **Tahap 1: Pelatihan Model (Google Colab / Jupyter Notebook)**

1. **Pemuatan Data:** Mengimpor file CSV dari dataset Kaggle ke dalam environment Python.  
2. **Pra-pemrosesan Data:** Memisahkan dataset menjadi fitur input (\$X\$) dan target (\$y\$), serta menghapus kolom `StudentID` dan `GPA`.  
3. **Training Model:** Melatih data menggunakan algoritma `RandomForestClassifier` atau `GradientBoostingClassifier` dari library `scikit-learn`.  
4. **Evaluasi & Eksport:** Memeriksa akurasi model (target \> 90%), kemudian menyimpan model terlatih menggunakan perintah:  
   `joblib.dump(model, 'model_nilai.pkl')`

## **Tahap 2: Pengembangan Web Prediktif (Streamlit / Flask)**

1. **Desain Antarmuka Form:**  
   1. Gunakan kontrol **Slider** untuk menginput data numerik (`StudyTimeWeekly` dan `Absences`).  
   2. Gunakan **Dropdown** atau **Radio Button** untuk data pilihan (`Tutoring`, `ParentalSupport`, dll).  
2. **Eksekusi Prediksi:**  
   1. Saat tombol **"Prediksi Nilai"** ditekan, aplikasi memuat berkas `model_nilai.pkl`.  
   2. Model mengolah input pengguna secara *real-time*.  
3. **Visualisasi & Output:**  
   1. Menampilkan kartu hasil berupa predikat nilai (misal: **Grade A \- Sangat Memuaskan**).  
   2. Menyajikan grafik probabilitas kelulusan serta memberikan rekomendasi/saran belajar otomatis berdasarkan hasil input.

