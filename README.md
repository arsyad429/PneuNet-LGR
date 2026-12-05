# PneuNet-LGR: Lung-Guided Residual Refinement for Parameter-Efficient Pneumonia Classification

**PneuNet-LGR** mengembangkan hasil reproduksi PneuNet untuk klasifikasi **NORMAL** dan **PNEUMONIA** pada chest X-ray. Pengembangan berfokus pada dua hal: **segmentasi paru sebagai preprocessing** dan **residual refinement dengan jumlah parameter classifier yang lebih kecil**. Penelitian dimulai dari reproduksi arsitektur pada paper Saranyaraj et al., dilanjutkan dengan kandidat E5, lalu disempurnakan menjadi E7-T melalui Context Bottleneck dan Global Response Normalization (GRN).

PneuNet-LGR adalah nama pendekatan pada repository ini. **E7-T**, yang juga ditulis `E7_T` atau kandidat `T` pada artefak, tetap menjadi nama implementasi classifier final agar hubungannya dengan notebook dan hasil eksperimen dapat ditelusuri. Repository memuat kode, notebook dengan output tersimpan, evaluasi, dan rangkaian ablasi pendukung. Penjelasan penelitian selengkapnya tersedia pada [laporan Checkpoint 2](Report/Laporan%20Studi%20Ablasi%20Arsitektur%20PneuNet.pdf).

## Perkembangan arsitektur: reproduksi awal → E5 → E7-T

### 1. PneuNet original yang direproduksi

Rancangan awal mengikuti komponen utama paper: convolutional stem, empat cabang ekstraksi fitur, SE setelah concatenation, downsampling, ASPP untuk konteks multiskala, learnable spatial pooling, dan classifier biner. Gambar berikut merupakan **diagram reproduksi proyek** yang menjadi titik awal pengembangan.

![Diagram PneuNet original yang direproduksi berdasarkan paper](images/pneunet_original.png)

Sumber rancangan: [paper PneuNet](https://doi.org/10.3389/fmed.2025.1713587), terutama Tabel 1 pada halaman 7. Detail implementasi reproduksi dan ketidakkonsistenan spesifikasi paper dibahas dalam laporan Checkpoint 2.

### 2. E5 sebagai modifikasi awal

E5 menambahkan **dua Detail Residual Block** dengan 32 channel setelah stem dan **dua Context Residual Block** dengan 128 channel setelah ASPP Fuse. SE ditempatkan secara independen pada masing-masing dari tiga cabang depthwise-separable. Pooling diubah menjadi **normalized learnable spatial pooling**, yang menghitung rata-rata fitur berbobot attention. E5 memiliki **785.192 parameter classifier** dan menjadi kandidat untuk eksperimen preprocessing setelah memperoleh Macro-F1 baseline tertinggi pada ablasi E0–E6, yaitu **94,68%** pada seed 42.

![Arsitektur PneuNet E5 sebagai modifikasi awal dengan detail residual, context residual, dan normalized spatial pooling](images/pneunet_e5.png)

E5 dipilih dari hasil ablasi awal. Performa pada kondisi input lain tetap diuji, termasuk penurunannya pada CLAHE + augmentasi sebelum pipeline segmentasi ditetapkan. Sumber: laporan, Bagian 4.2.4 dan Tabel 18.

### 3. E7-T sebagai modifikasi lanjutan dan classifier PneuNet-LGR

Pada E5, dua Context Residual Block menyumbang **590.848 parameter**. E7-T menggantinya dengan **dua Context Bottleneck** yang memakai alur `Conv 1×1: 128→64 → depthwise Conv 3×3 → Conv 1×1: 64→128`, dengan dilation 1 dan 2 serta residual connection. **GRN** ditambahkan setelah pemrosesan konteks dan sebelum normalized pooling untuk mempelajari penyesuaian respons channel. Stem, detail residual, cabang ekstraksi, ASPP, dan normalized pooling dipertahankan.

![Arsitektur PneuNet E7-T sebagai pengembangan lanjutan dengan Context Bottleneck dan Global Response Normalization](images/pneunet_e7_t.png)

Total parameter classifier menjadi **229.544**, turun sekitar **70,8% dibanding E5**. GRN menyumbang 256 parameter terlatih. Jumlah ini hanya mencakup classifier, sehingga biaya model segmentasi U-Net perlu dihitung terpisah dalam evaluasi pipeline keseluruhan.

Gambar ditampilkan sesuai berkas sumber. Pada diagram E7-T, cabang ketiga dan keempat berlabel `1×3` dan `3×1`. [Implementasi yang tersedia](pneunet_e7_t.py) memakai depthwise convolution **3×3 pada ketiga cabang depthwise-separable**. Spesifikasi eksekusi dan hasil tersimpan mengacu pada kode tersebut. Sumber pengembangan: laporan, Bagian 4.2.6.

## Kontribusi pengembangan dari paper PneuNet

Kontribusi yang diajukan pada proyek ini adalah integrasi **input berbasis mask paru**, **residual refinement**, **normalized spatial pooling**, dan **pemrosesan konteks yang lebih hemat parameter** pada hasil reproduksi PneuNet, disertai pengujian ablasi. Residual learning, SE, depthwise convolution, dan GRN merupakan metode yang sudah dikenal dan diadaptasi untuk rancangan ini.

| Aspek | Rujukan awal dan reproduksi | Pengembangan dalam proyek |
|---|---|---|
| Input klasifikasi | Paper menjelaskan resize 224×224 dan normalisasi. | Pipeline P3 ditetapkan secara eksplisit: mask U-Net ResNet34, CLAHE, hard mask, letterbox, dan augmentasi khusus train. |
| Channel attention | SE setelah concatenation pada Tabel 1 paper dan diagram reproduksi awal. | Tiga SE independen, masing-masing pada satu cabang depthwise-separable, digunakan dalam E5 dan E7-T. |
| Pemrosesan detail | Stem diteruskan ke cabang paralel. | Dua residual block 32 channel ditambahkan setelah stem untuk memperdalam pemrosesan pola lokal. |
| Pemrosesan konteks | ASPP diikuti pooling. | E5 menambahkan dua residual block setelah ASPP Fuse. E7-T menggantinya dengan Context Bottleneck berdilasi 1 dan 2. |
| Agregasi spasial | Implementasi pooling awal memakai penjumlahan fitur berbobot attention. | E5 dan E7-T membagi hasil penjumlahan tersebut dengan total attention, sehingga menghasilkan rata-rata tertimbang tanpa parameter tambahan untuk operasi normalisasinya. |
| Respons channel akhir | Tidak ada GRN pada rancangan awal. | E7-T menambahkan GRN sebelum normalized pooling, dengan 256 parameter terlatih. |

Perubahan arsitektur diuji melalui konfigurasi E0–E6 sebelum pengembangan E7-T. RBF merupakan modul yang diuji pada E6 dan tidak digunakan pada E5 maupun E7-T. Perbedaan jumlah parameter yang dilaporkan paper dan implementasi reproduksi dibahas pada laporan, sehingga angka parameter paper tidak dipakai sebagai hitungan ulang model di repository ini.

### Segmentasi paru sebagai preprocessing: pipeline P3

Analisis Grad-CAM pada reproduksi awal memperlihatkan contoh aktivasi di luar paru. Temuan ini memotivasi pengujian preprocessing yang membatasi masukan pada wilayah paru. Dua pembuat mask, **HybridGNet/CheXmask** dan **U-Net ResNet34**, dibandingkan melalui crop, hard mask, serta crop + mask pada jalur P1–P3. Bersama kontrol tanpa segmentasi, tahap awal mencakup **21 konfigurasi**.

Pipeline yang dipilih untuk benchmark lanjutan adalah:

```text
CXR asli → mask paru U-Net ResNet34 → CLAHE pada citra
         → hard mask di luar paru → letterbox 224×224
         → augmentasi khusus train → classifier E5 / E7-T
```

- U-Net menghasilkan mask kedua paru dengan threshold **0,20**. Segmentasi dilakukan sebelum klasifikasi.
- CLAHE memakai clip limit **2,5** dan tile grid **8×8**. Hard mask mengisi wilayah di luar paru dengan nol.
- Letterbox mempertahankan rasio aspek. Input classifier adalah grayscale FP32 **0–255**, lalu disalin menjadi tiga channel di dalam model.
- Train dialokasikan sekitar **50% tanpa augmentasi tambahan, 25% rotasi ±15°, dan 25% Gaussian blur σ 0,5–1,5**. Jumlah sampel train tetap. Validation dan test tidak diaugmentasi.

**P3 dipilih berdasarkan konsistensi pada tiga seed.** Pada hard mask U-Net, P1 memperoleh skor terbaik satu run sebesar 95,17%, tetapi rerata tiga seednya 73,52 ± 30,97%. P3 menghasilkan **93,14 ± 0,24%**, sedangkan P4 menghasilkan 90,45 ± 4,46%. Angka ini berasal dari studi preprocessing E5 pada Tabel 17, terpisah dari benchmark multi-seed akhir pada Tabel 22.

Tujuan segmentasi adalah mengurangi kesempatan classifier memanfaatkan fitur di luar paru. Grad-CAM dipakai sebagai analisis kualitatif, dan konsentrasi perhatian di dalam paru belum diukur secara kuantitatif. Mask paru juga bukan anotasi lokasi pneumonia. [Implementasi preprocessing P3](preprocess_p3.py) · [Metode dan arsitektur](docs/METODE_DAN_ARSITEKTUR.md)

## Ringkasan hasil E7-T

Hasil E7_T yang dilaporkan berasal dari kandidat T, seed 42, checkpoint epoch 6, dengan **229,544 parameter**, **accuracy test 95.3526%** dan **F1 macro test 95.0635%** pada 624 citra. Ambang keputusan adalah 0,5. [Metrik sumber](outputs/test_metrics.json) · [Metadata pemilihan](outputs/selection.json)

## Isi repository

```text
PneuNet-LGR/
  README.md
  E7B15_Final.ipynb
  pneunet_e7_t.py
  preprocess_p3.py
  train_pneunet_e7_t.py
  report_e7_t.py
  benchmark_e7_t_latency.py
  requirements.txt
  images/      tiga diagram perkembangan arsitektur
  Report/      laporan Checkpoint 2 dalam format PDF
  docs/        penjelasan metode dan panduan reproduksi
  data/        metadata sumber, rencana augmentasi dan checksum
  outputs/     seluruh hasil E7_T yang dapat dibagikan
  ablation/    empat notebook dan folder output masing-masing
  manifests/   inventaris file, checksum dan catatan pengecualian
```

Panduan hasil dan dokumentasi tersedia pada README di folder masing-masing. Dataset, cache tensor citra, mask mentah dan semua bobot model tidak disertakan. Kode arsitektur tetap disertakan. Gambar contoh pada visualisasi merupakan bagian laporan eksperimen. File NPZ yang disimpan hanya berisi heatmap Grad-CAM dan indeks contoh.

## Classification report E7_T

Precision, recall dan F1 pada tabel berikut memakai skala 0–1. Support adalah jumlah citra. Laporan train dan validation juga tersedia di outputs/.

| Kelas / agregat | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| NORMAL | 0.9289 | 0.9487 | 0.9387 | 234 |
| PNEUMONIA | 0.9688 | 0.9564 | 0.9626 | 390 |
| macro avg | 0.9489 | 0.9526 | 0.9506 | 624 |
| weighted avg | 0.9538 | 0.9535 | 0.9536 | 624 |

[Classification report JSON](outputs/test_report.json) · [Prediksi setiap citra test](outputs/test_predictions.csv)

## Learning curve

Kurva berasal dari history.csv eksperimen arsip. E7_T selesai pada epoch 15 dan checkpoint terpilih berada pada epoch 6. Pemilihan epoch memakai validation macro-F1, sedangkan early stopping memakai validation loss.

![Learning curve E7_T](outputs/learning_curve.png)

[Riwayat per epoch](outputs/history.csv)

## Confusion matrix

Baris menunjukkan label sebenarnya dan kolom menunjukkan prediksi. NORMAL = 0, PNEUMONIA = 1. Dari 624 citra, terdapat 222 true negative, 12 false positive, 17 false negative dan 373 true positive.

![Confusion matrix test E7_T](outputs/test_confusion_matrix.png)

[Confusion matrix CSV](outputs/test_confusion_matrix.csv) · [Train](outputs/train_confusion_matrix.png) · [Validation](outputs/val_confusion_matrix.png)

## Grad-CAM

Panel berikut membandingkan PneuNet E7_T, PneuNet E5 P3, DenseNet121-RSNA, RAD-DINO, dan DINOv3 ViT-L/16 pada citra input P3 yang sama. Baris TP, TN, FP, dan FN dipilih berdasarkan prediksi E7_T. Seluruh heatmap menggunakan target PNEUMONIA (+logit), termasuk pada citra dengan label asli NORMAL.

![Perbandingan Grad-CAM target PNEUMONIA pada contoh TP, TN, FP, dan FN](outputs/tp_tn_fp_fn_target_1.png)

[Buka gambar ukuran penuh](outputs/tp_tn_fp_fn_target_1.png)

## Benchmark klasifikasi dan latency

Metrik klasifikasi berasal dari final_comparison.csv pada test P3 yang sama. Latency di bawah berasal dari pengukuran lima model pada run A100 yang sama, bukan gabungan latency historis dari eksperimen berbeda.

| Model | Parameter | Accuracy (%) | F1 macro (%) | Mean batch 1 (ms) | Median batch 1 (ms) | Median batch 32 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| E7 T | 229,544 | 95.3526 | 95.0635 | 34.12 | 11.11 | 88.11 |
| PneuNet_E5_P3 | 785,192 | 93.9103 | 93.4095 | 30.63 | 12.09 | 102.46 |
| DenseNet121_RSNA | 6,948,609 | 95.3526 | 95.0122 | 88.09 | 96.74 | 99.19 |
| RAD_DINO | 86,581,249 | 92.9487 | 92.5636 | 72.31 | 85.68 | 154.42 |
| DINOv3_ViTL16 | 303,130,625 | 95.0321 | 94.7401 | 170.10 | 181.58 | 441.96 |

Pengukuran memakai **NVIDIA A100-SXM4-80GB**, input **224 × 224**, FP32, AMP dan TF32 mati, serta CUDA Events pada input yang sudah berada di GPU. Setiap batch memakai 3 sesi, 30 warmup dan 100 pengukuran per sesi, sehingga terdapat 300 sampel. Waktu baca data, segmentasi, preprocessing di CPU, loading model dan transfer input tidak termasuk. Waktu batch 32 adalah waktu satu batch, bukan waktu per gambar.

GPU dipakai bersama. Aktivitas proses lain terdeteksi pada **368 dari 390 sampel pemantauan**, sehingga mean dan median dilaporkan bersama agar variasi waktunya terlihat. Hasil ini tidak diperlakukan sebagai benchmark GPU senggang.

[Klasifikasi seluruh model](outputs/final_comparison.csv) · [Latency lengkap](outputs/latency/20261120T023942_313817Z_y7u3yg4f/latency_summary.csv) · [Metadata GPU](outputs/latency/20261120T023942_313817Z_y7u3yg4f/environment.json) · [Benchmark P3 sebelumnya](ablation/benchmark_P3_seed42.ipynb)

### Benchmark multi-seed pada laporan Checkpoint 2

Laporan juga memuat benchmark pelatihan ulang pada seed **42, 123, dan 3407**. Tabel berikut menyalin Macro-F1 test dari **Tabel 22**. SD adalah simpangan baku sampel antar-run.

| Model | Seed 42 (%) | Seed 123 (%) | Seed 3407 (%) | Rerata ± SD (%) |
|---|---:|---:|---:|---:|
| PneuNet E5 P3 | 90,88 | 94,77 | 92,03 | 92,56 ± 2,00 |
| RAD-DINO | 91,68 | 91,68 | 88,42 | 90,59 ± 1,88 |
| DINOv3 ViT-L/16 | 92,95 | 92,61 | 95,13 | **93,56 ± 1,36** |
| DenseNet121-RSNA | 93,53 | 92,78 | 90,73 | 92,35 ± 1,45 |
| PneuNet E7-T | 93,73 | 91,82 | 89,78 | 91,78 ± 1,97 |

Pada E7-T, benchmark awal memakai Adam LR 0,001 dan kernel L2 0,001, dengan checkpoint epoch 6. Benchmark multi-seed memakai LR 0,0001 dan kernel L2 0, dengan checkpoint seed 42 pada epoch 22. Karena protokol berubah, hasil test 95,06% pada benchmark awal dan 93,73% pada pelatihan ulang seed 42 tidak dianggap pengulangan identik. Menurut laporan, keduanya memakai test set dengan checksum yang sama.

E7-T unggul pada benchmark awal, sedangkan DINOv3 memperoleh rerata Macro-F1 tertinggi pada benchmark multi-seed. Hasil ini mendukung potensi classifier ringan dengan parameter lebih sedikit, sekaligus menunjukkan bahwa keunggulan performanya belum konsisten pada seluruh protokol dan seed. Sumber: [laporan Checkpoint 2, Bagian 5.3.5 dan Tabel 22](Report/Laporan%20Studi%20Ablasi%20Arsitektur%20PneuNet.pdf).

## Rangkaian ablasi

[Panduan folder ablation](ablation/README.md)

| Notebook / studi | Percobaan | Hasil tersimpan |
|---|---|---|
| [Segmentasi paru-paru](ablation/PneuNet_E5_3Level_Segmentation_Ablation_FIXED.ipynb) | Dua segmenter, tiga perlakuan ROI, P1–P3 dan kontrol tanpa segmentasi. Tahap awal memiliki 21 konfigurasi seed 42. Bagian lanjutan menguji hard mask U-Net pada P1–P4 dengan seed 42, 123, dan 3407. | [Output](ablation/output_pneunet_e5_segmentation_3level/) |
| [Faktorial CLAHE × augmentasi](ablation/PneuNet_E5_Factorial_2x2_CLAHE_Augmentation.ipynb) | Empat kondisi E5: baseline, CLAHE saja, augmentasi saja, serta CLAHE + augmentasi. Seluruh kondisi memakai normalisasi /255 agar skala intensitas sama. | [Output](ablation/output_pneunet_e5_factorial_2x2/) |
| [Ablasi preprocessing E5](ablation/reproduce_pneunet_e5_data_ablation_batch32.ipynb) | Lima kondisi dengan arsitektur E5 dan batch fisik 32: RAW 0–255, normalisasi /255, CLAHE, rotasi 50% train, dan Gaussian blur 50% train. Rotasi dan blur tidak diterapkan pada validation/test utama. | [Output](ablation/output_pneunet_e5_data_ablation_batch32/) |
| [Benchmark model pada P3](ablation/benchmark_P3_seed42.ipynb) | PneuNet E5 P3 seed 42 dibandingkan dengan DenseNet121-RSNA, RAD-DINO dan DINOv3 ViT-L/16 pada split yang sama. Notebook ini juga memuat evaluasi, atribusi, VRAM dan efisiensi GPU. | [Output](ablation/output_benchmark_P3_seed42/) |

P1 dan P4 pada studi segmentasi memakai /255. P2 dan P3 studi tersebut memakai skala 0–255. Seluruh jalur faktorial 2×2 memakai /255. Oleh karena itu, nama kondisi yang mirip antar-notebook tidak selalu memiliki skala input yang sama.

## Membaca dan mereproduksi hasil

Buka [E7B15_Final.ipynb](E7B15_Final.ipynb) untuk membaca hasil E7_T tanpa menjalankan training. Notebook ablasi tetap mempertahankan konfigurasi riset dan output historisnya. Baca hasil tersimpan tanpa Run All. Notebook besar dapat dibuka menggunakan Jupyter apabila pratinjau GitHub tidak tersedia.

Untuk training atau inferensi baru, siapkan dataset, mask dan bobot yang diperlukan di lingkungan lokal. Lihat [panduan reproduksi](docs/REPRODUCTION.md), [metode dan arsitektur](docs/METODE_DAN_ARSITEKTUR.md), serta [dependensi utama](requirements.txt). Tidak ada training atau benchmark baru yang dijalankan saat menyiapkan folder repository ini.

## Cara membaca hasil penelitian

Epoch terbaik T dipilih melalui validation. Hasil E7_T ini merupakan hasil eksploratif dan test tersebut tidak menjadi holdout independen baru. Selisih F1 macro terhadap DenseNet121-RSNA sekitar 0,0513 poin persentase pada 624 citra pada benchmark awal dan bukan bukti signifikansi statistik. Hasil multi-seed pada laporan menunjukkan bahwa peringkat model berubah. Validasi dataset eksternal, evaluasi kualitas mask, serta ablasi terpisah manfaat Context Bottleneck dan GRN masih diperlukan. Catatan asli dipertahankan pada outputs/selection.json dan outputs/test_outcome.json.

## Bobot Model PneuNet E5 dan E7

Bobot model dapat diakses melalui tautan google drive berikut: https://drive.google.com/drive/folders/1GG9Jg_ULKTz9zE-IYg2pxW8_9Mzf-kPp?usp=sharing

## Laporan dan referensi

- **Laporan Checkpoint 2:** [Laporan Studi Ablasi Arsitektur PneuNet](Report/Laporan%20Studi%20Ablasi%20Arsitektur%20PneuNet.pdf). Memuat dasar keputusan preprocessing P3, ablasi E0–E6, pengembangan E7-T, hasil benchmark, pengujian multi-seed, dan keterbatasan penelitian.
- **Paper yang direproduksi:** D. Saranyaraj, V. Shrinaath, A. Nayak, dan R. Vishal, “PneuNet: A lightweight convolutional neural network with multiscale feature fusion for automated pneumonia detection from chest X-rays,” *Frontiers in Medicine*, vol. 12, Art. no. 1713587, 2026, doi: [10.3389/fmed.2025.1713587](https://doi.org/10.3389/fmed.2025.1713587).
- **Implementasi final:** [pneunet_e7_t.py](pneunet_e7_t.py). Definisi layer, Context Bottleneck, GRN, normalized pooling, dan classifier yang mendasari hasil tersimpan.

Repository publik: [arsyad429/PneuNet-LGR](https://github.com/arsyad429/PneuNet-LGR).
