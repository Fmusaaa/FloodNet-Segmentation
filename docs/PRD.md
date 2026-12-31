# PRD — Segmentasi Semantik Multikelas Citra Udara Pascabanjir (FloodNet): U-Net vs DeepLabV3+

| Item | Nilai |
|---|---|
| Nama proyek | `floodnet-seg` (folder `~/FloodNet-Segmentation`) |
| Versi PRD | 2.3 — 31 Desember 2026 (klaim kebaruan dan studi terdekat dibetulkan, lihat §20) |
| Status | **DISETUJUI**; keputusan §17 dikunci penulis di F0 (14 Des 2026) dengan nilai default |
| Dibangun | **Dari nol** di sesi Claude Code baru. Proyek lama (`~/Segmentation-U-Net`, biner 2 label) hanya rujukan pengalaman |
| Luaran | Kode yang dapat direproduksi + hasil eksperimen + naskah paper template AICT (Inggris + draf Indonesia) + bahan presentasi |

## Daftar isi

1. Latar belakang dan alasan pindah ke FloodNet
2. Tujuan, pertanyaan penelitian, hipotesis
3. Ruang lingkup
4. Cara kerja asisten kode
5. Dataset FloodNet
6. Model
7. Pelatihan
8. Desain eksperimen
9. Evaluasi dan statistik
10. Reprodusibilitas
11. Arsitektur perangkat lunak
12. Antarmuka perintah (CLI)
13. Luaran eksperimen
14. Paper
15. Dokumentasi dan bahan belajar
16. Fase kerja dan kriteria selesai
17. Keputusan (default)
18. Risiko
19. Glosarium
20. Catatan perubahan

---

## 1. Latar belakang dan alasan pindah ke FloodNet

Proyek sebelumnya memakai dataset Flood Area Segmentation (290 foto) dengan **mask biner**: setiap piksel hanya
"banjir" (1) atau "bukan banjir" (0). Masalahnya bukan pada perbandingan U-Net vs DeepLabV3+, tetapi pada datanya:
segmentasi biner terlalu sederhana dan tidak bisa menunjukkan, misalnya, **jalan mana yang tergenang** atau **bangunan
mana yang terendam**.

**FloodNet** (Rahnemoonfar dkk., IEEE Access 2021) berisi foto drone resolusi tinggi pascabadai Harvey dengan mask
**10 kelas**. Ini segmentasi **multikelas**: setiap piksel diberi satu dari 10 label. Model harus membedakan:

- objek tergenang vs tidak tergenang (bangunan, jalan);
- air banjir vs air alami (kolam, perairan);
- objek kecil dan jarang (kendaraan, kolam renang).

Inilah nilai tambah yang diminta dosen ("lebih dari 2 label") dan lebih relevan untuk tanggap bencana.

Pelajaran dari proyek lama yang diterapkan di sini:

| Pelajaran | Penerapan |
|---|---|
| Ada pasangan foto–mask rusak | Pemeriksaan integritas wajib di Fase 2 |
| Perbandingan tanpa encoder sama sulit ditafsirkan | Tambah run kontrol DeepLabV3+ ResNet-34 (K3) |
| Satu run per model rawan kebetulan | 3 seed per model (K4) + uji berpasangan per foto |
| Training mati saat sesi chat ditutup | Training dijalankan dengan `nohup`, bisa dilanjutkan |
| CSV rusak setelah dibuka di Excel | Hasil mentah hanya-baca; laporan dibangun ulang dari hasil mentah |
| Paper butuh info GPU, CPU, versi pustaka | Dicatat otomatis di setiap run |

## 2. Tujuan, pertanyaan penelitian, hipotesis

### 2.1 Tujuan

| # | Tujuan | Ukuran keberhasilan |
|---|---|---|
| T1 | Melatih U-Net + ResNet-34 dan DeepLabV3+ + ResNet-50 untuk segmentasi 10 kelas FloodNet | mIoU test dilaporkan (rerata ± sd 3 seed) |
| T2 | Membandingkan kedua model secara adil dan teruji statistik | Wilcoxon berpasangan per foto + koreksi Holm |
| T3 | Memisahkan pengaruh **arsitektur decoder** dari pengaruh **ukuran encoder** | Run kontrol DeepLabV3+ ResNet-34 |
| T4 | Menganalisis kelas sulit (tergenang vs tidak, air banjir vs air alami, objek kecil) | IoU per kelas + confusion matrix |
| T5 | Mengukur efisiensi | Parameter, GFLOPs, latensi GPU/CPU, waktu latih |
| T6 | Naskah paper template AICT | ≥ 50 referensi; ≥ 70% jurnal; ≥ 70% jurnal terbit 2023–2026 |
| T7 | Bahan presentasi yang bisa dijelaskan sendiri | `docs/PENJELASAN.md` (§15) |

### 2.2 Pertanyaan penelitian

| RQ | Pertanyaan |
|---|---|
| RQ1 | Seberapa baik U-Net-ResNet34 dan DeepLabV3+-ResNet50 menyegmentasi 10 kelas FloodNet (mIoU, Dice, akurasi piksel)? |
| RQ2 | Apakah perbedaan keduanya signifikan secara statistik? |
| RQ3 | Seberapa besar perbedaan itu berasal dari decoder dan seberapa besar dari encoder (ResNet-34 vs ResNet-50)? |
| RQ4 | Kelas mana yang paling sulit, dan kesalahan apa yang paling sering (mis. jalan tergenang ↔ jalan kering, air ↔ jalan tergenang)? |
| RQ5 | Bagaimana kompromi akurasi vs kecepatan kedua model untuk pemakaian di lapangan? |

### 2.3 Hipotesis (dikunci sebelum training)

| H | Pernyataan | Diuji dengan |
|---|---|---|
| H1 | DeepLabV3+-R50 ≥ U-Net-R34 dalam mIoU (konteks multi-skala ASPP + encoder lebih besar) | M2 vs M1 |
| H2 | Pada encoder yang sama (R34), perbedaan decoder lebih kecil daripada perbedaan M1 vs M2 | M1 vs M3, M3 vs M2 |
| H3 | U-Net unggul pada kelas kecil/tipis (kendaraan, kolam, tepi jalan) karena skip connection multi-skala | IoU per kelas |
| H4 | Kelas tersulit: kendaraan, kolam, dan pasangan tergenang/tidak tergenang | IoU per kelas + confusion matrix |
| H5 | DeepLabV3+-R50 lebih lambat dan lebih berat daripada U-Net-R34 | Tabel efisiensi |

Arah H1 dan H3 belum pasti; hasil apa pun dilaporkan apa adanya.

## 3. Ruang lingkup

**Masuk:**
- Dataset FloodNet-Supervised v1.0, split resmi train/val/test.
- M1: U-Net + ResNet-34 (ImageNet). M2: DeepLabV3+ + ResNet-50 (ImageNet). M3 (kontrol): DeepLabV3+ + ResNet-34.
- Loss Cross Entropy + Dice, optimizer AdamW, augmentasi (selalu aktif).
- 3 seed per model; uji statistik; analisis per kelas; efisiensi.
- Naskah paper Inggris (template AICT) + draf Indonesia.

**Keluar:**
- Tugas VQA dan klasifikasi gambar FloodNet.
- Model lain (PSPNet, SegFormer, SAM): hanya rujukan literatur.
- Semi-supervised (gambar tak berlabel FloodNet Track 2).

## 4. Cara kerja asisten kode (Claude Code)

1. Baca PRD bagian fase yang dikerjakan. Sebelum tiap fase, jelaskan singkat **apa** dan **kenapa** dalam bahasa Indonesia sederhana.
2. Identifier bahasa Inggris; komentar, docstring, pesan CLI, dan grafik laporan dalam bahasa Indonesia; gambar paper dalam bahasa Inggris.
3. Semua angka (seed, ukuran, hiperparameter, ambang, ID kelas) hanya dari `configs/`. Tidak ada angka ajaib di kode.
4. **Data test tidak pernah dipakai** untuk memilih epoch, hiperparameter, atau ambang. Pemilihan model hanya dari val.
5. Keputusan §17 tidak diubah setelah melihat hasil test; perubahan dicatat di §20.
6. Tidak meng-commit dataset, checkpoint, atau hasil mentah besar.
7. Setiap fase ditutup dengan `pytest` lulus + perintah verifikasi + commit bernomor fase (`F3: ...`).
8. Laporkan hasil apa adanya, termasuk yang tidak signifikan atau gagal.
9. Untuk perintah yang lama (training), jalankan sebagai proses latar dengan log ke berkas; jangan menunggu di foreground.
10. Bila ada fakta yang belum pasti (ID kelas, jumlah split), **periksa dari data**, jangan menebak.

## 5. Dataset FloodNet

### 5.1 Sumber

| Item | Nilai | Status |
|---|---|---|
| Nama | FloodNet-Supervised v1.0 | README resmi |
| Repo | https://github.com/BinaLab/FloodNet-Supervised_v1.0 | README resmi |
| Unduhan | Dropbox (link di README repo) | README resmi; ukuran total tidak disebut |
| Isi | 2.343 foto RGB 4000 × 3000 px + mask segmentasi, diambil dengan DJI Mavic Pro pascabadai Harvey | README resmi |
| Split | ±60/20/20%; jumlah per split **diharapkan** train 1.445, val 450, test 448 | **Verifikasi di Fase 2** |
| Lisensi | Community Data License Agreement – Permissive 1.0 (https://cdla.io/permissive-1-0/) | README resmi |
| Sitasi | M. Rahnemoonfar, T. Chowdhury, A. Sarkar, D. Varshney, M. Yari, R. R. Murphy, "FloodNet: A High Resolution Aerial Imagery Dataset for Post Flood Scene Understanding," *IEEE Access*, vol. 9, pp. 89644–89654, 2021, doi: 10.1109/ACCESS.2021.3090981 | README resmi |
| Lokasi lokal | `data/FloodNet/FloodNet-Supervised_v1.0/` (gitignore; diatur di `configs/base.yaml`) | Diubah 1.1 (§20) |

Penulis mengunduh sendiri dari Dropbox, lalu mengekstrak ke `data/raw/`. Asisten kode tidak mengunduh atas nama penulis.

### 5.2 Kelas

README menulis daftar bernomor 1–10. **Nilai piksel sebenarnya di mask harus diperiksa** (kemungkinan besar 0–9).
`configs/classes.yaml` diisi **setelah** pemeriksaan:

| Urutan README | Kelas | Kelompok analisis |
|---|---|---|
| 1 | Background | latar |
| 2 | Building Flooded | tergenang |
| 3 | Building Non-Flooded | tidak tergenang |
| 4 | Road Flooded | tergenang |
| 5 | Road Non-Flooded | tidak tergenang |
| 6 | Water | air |
| 7 | Tree | vegetasi |
| 8 | Vehicle | objek kecil |
| 9 | Pool | objek kecil / air |
| 10 | Grass | vegetasi |

Warna untuk visualisasi ditetapkan sekali di `classes.yaml` dan dipakai konsisten di semua gambar.

### 5.3 Pemeriksaan integritas (wajib, Fase 2)

| Cek | Tindakan bila gagal |
|---|---|
| Setiap foto punya mask (pencocokan nama, mis. `*_lab.png`) | Laporkan; foto tanpa mask dikeluarkan |
| Foto & mask terbaca, ukurannya sama | Buang, catat alasannya |
| Nilai piksel mask ⊆ himpunan ID kelas | Laporkan nilai asing; **berhenti dan tanya penulis** sebelum memetakan |
| Jumlah per split | Bandingkan dengan 1.445 / 450 / 448; catat selisih |
| Duplikat antar-split (hash persepsi) | Laporkan (kebocoran data) |
| Statistik | Frekuensi piksel per kelas per split; jumlah foto yang memuat tiap kelas |

Keluaran: `results/data/integrity.csv`, `results/data/class_stats.csv`, `results/data/RINGKASAN_DATA.md`.

### 5.4 Prapemrosesan

| Langkah | Nilai | Alasan |
|---|---|---|
| Resize offline (cache) | Foto 4000×3000 → **1024×768** (INTER_AREA); mask → 1024×768 (NEAREST) | 12 juta piksel per foto terlalu berat; rasio 4:3 dipertahankan; 768 dan 1024 kelipatan 32 |
| Training | Potongan acak **512×512** dari citra 1024×768 + augmentasi | Batch muat di GPU 8–16 GB |
| Validasi & test | Citra **utuh 1024×768**, tanpa augmentasi | Konteks penuh; sama untuk semua model |
| Normalisasi | Rerata/sd ImageNet | Encoder pralatih ImageNet |
| Resolusi evaluasi | 1024×768 terhadap mask yang di-resize NEAREST | Dicatat jelas di paper (K6) |

### 5.5 Pembagian data

Memakai **split resmi**: train untuk melatih, val untuk early stopping & pemilihan checkpoint, test **hanya sekali** di
akhir untuk angka paper. Tidak memakai cross-validation karena test resmi (±448 foto) cukup besar dan membuat hasil
sebanding dengan literatur FloodNet.

## 6. Model

| ID | Model | Encoder | Bobot awal | Peran |
|---|---|---|---|---|
| **M1** | U-Net | ResNet-34 | ImageNet | Model utama 1 (rencana penulis) |
| **M2** | DeepLabV3+ | ResNet-50 | ImageNet | Model utama 2 (rencana penulis) |
| **M3** | DeepLabV3+ | ResNet-34 | ImageNet | **Kontrol**: encoder sama dengan M1, untuk memisahkan efek decoder vs encoder |

Implementasi: `segmentation_models_pytorch` (smp) dengan `classes = 10`, keluaran logit 10 kanal → softmax → argmax.

- **U-Net**: decoder 5 tahap (256, 128, 64, 32, 16 kanal), skip connection di setiap skala.
- **DeepLabV3+**: output stride 16, ASPP (atrous rate 12/24/36, separable), satu skip fitur tingkat rendah stride 4,
  upsampling ×4 (bawaan smp).

## 7. Pelatihan

### 7.1 Hiperparameter (sama untuk M1–M3)

| Parameter | Nilai |
|---|---|
| Masukan latih | Potongan 512×512 dari citra 1024×768 |
| Batch | 8 (turunkan ke 4 bila VRAM < 12 GB; dicatat) → **4 untuk semua model** (RTX 4050 Laptop 6 GB, §20) |
| Optimizer | AdamW, lr 3 × 10⁻⁴, weight decay 10⁻⁴ |
| Jadwal lr | Warmup linear 3 epoch, lalu cosine annealing |
| Epoch maksimum | 100 |
| Early stopping | Patience 20 pada **mIoU val**; simpan checkpoint terbaik |
| Loss | Cross Entropy + Dice multikelas (softmax), bobot 1 : 1 |
| Bobot kelas di CE | Tidak (K5); ketidakseimbangan kelas dianalisis di hasil |
| Presisi | AMP (float16) di CUDA, dicatat |
| Seed | 3 seed per model: 42, 43, 44 (K4) |

### 7.2 Augmentasi (selalu aktif pada data latih)

| Augmentasi | Parameter |
|---|---|
| Random scale + crop | Skala 0,5–1,5 dari 1024×768, lalu potong 512×512 (pad bila perlu, label pad = diabaikan) |
| Flip horizontal & vertikal | p = 0,5 masing-masing (citra udara tidak punya arah atas/bawah) |
| Rotasi 90° acak | p = 0,5 |
| Kecerahan, kontras, saturasi | ±20% |
| Hue | ±5° |
| Blur Gauss | p = 0,1 |

Piksel padding diberi label `ignore_index` (mis. 255) dan diabaikan oleh loss dan metrik.

### 7.3 Ketahanan pelatihan

- Bisa dilanjutkan: run yang sudah punya `test_metrics.csv` dilewati; checkpoint `last.pt` per epoch untuk lanjut di tengah.
- Training dijalankan dengan `nohup` + log berkas (Linux/Mac); di Windows dengan `Start-Process` + log berkas (§20).
- `run_info.json` per run: GPU, VRAM, CPU, OS, versi Python/PyTorch/CUDA/smp, git commit, hash konfigurasi, hash daftar
  split, seed, waktu, epoch berhenti, epoch terbaik, mIoU val terbaik.

## 8. Desain eksperimen

| ID | Model | Seed | Jumlah run |
|---|---|---|---|
| M1 | U-Net + ResNet-34 | 42, 43, 44 | 3 |
| M2 | DeepLabV3+ + ResNet-50 | 42, 43, 44 | 3 |
| M3 | DeepLabV3+ + ResNet-34 (kontrol) | 42, 43, 44 | 3 |
| **Total** | | | **9 run** |

Perkiraan waktu (GPU kelas RTX 3060/T4, 1.445 foto, potongan 512): ±1–2 jam per run, **±10–18 jam total**. Urutan
eksekusi: M1-s42 → M2-s42 → M3-s42 (hasil awal lengkap), lalu seed 43 dan 44. Bila waktu GPU kurang, minimal 1 seed per
model dan keterbatasan ini ditulis di paper.

Perbandingan terencana:
1. M1 vs M2 — pertanyaan utama (rencana penulis).
2. M1 vs M3 — efek decoder (encoder sama, ResNet-34).
3. M3 vs M2 — efek encoder (decoder sama, DeepLabV3+).

## 9. Evaluasi dan statistik

### 9.1 Metrik (pada test, 1024×768, piksel `ignore` dikecualikan)

| Metrik | Definisi | Peran |
|---|---|---|
| **mIoU** | Rerata IoU 10 kelas dari confusion matrix gabungan seluruh test | **Metrik utama** (standar FloodNet) |
| IoU per kelas | TPₖ / (TPₖ + FPₖ + FNₖ) | Analisis kelas sulit |
| Mean Dice | Rerata Dice 10 kelas | Diminta rencana penulis |
| Pixel accuracy | Piksel benar / semua piksel | Diminta rencana penulis (didominasi kelas besar, jangan jadi acuan tunggal) |
| Mean class accuracy | Rerata recall per kelas | Pelengkap untuk kelas tidak seimbang |
| Confusion matrix | 10 × 10, dinormalisasi per baris | Melihat kelas yang tertukar |
| mIoU kelompok "tergenang" | Rerata IoU Building Flooded, Road Flooded | Relevansi tanggap bencana |
| mIoU per foto | Rerata IoU kelas yang muncul di GT atau prediksi foto itu | Bahan uji berpasangan |

### 9.2 Statistik

| Analisis | Metode |
|---|---|
| Variasi antar-seed | Rerata ± sd mIoU dari 3 seed |
| Selang kepercayaan | Bootstrap atas foto test (2.000 resampel) untuk mIoU gabungan |
| Uji berpasangan antar-model | **Wilcoxon signed-rank** pada mIoU per foto (rerata 3 seed per foto), dua sisi |
| Koreksi uji berganda | **Holm** atas 3 perbandingan §8, α = 0,05 |
| Ukuran efek | Rank-biserial r |
| Per kelas | Selisih IoU per kelas + CI bootstrap; dilaporkan deskriptif (tanpa klaim signifikansi per kelas) |

### 9.3 Analisis tambahan

- Kelas tersulit dan pasangan kelas yang paling sering tertukar (dari confusion matrix).
- Contoh visual: foto, ground truth, M1, M2 dengan palet kelas yang sama.
- Kasus gagal: 5 foto test dengan mIoU terendah untuk tiap model + dugaan penyebab.
- Efisiensi: parameter, GFLOPs (1024×768), latensi median GPU & CPU (5 pemanasan + 30 ulangan, batch 1), waktu latih per run.
- Pembanding literatur: angka baseline FloodNet dari paper aslinya dan paper lain **setelah dibaca dari PDF**, dengan catatan perbedaan protokol (resolusi, split, epoch).

## 10. Reprodusibilitas

| Item | Penerapan |
|---|---|
| Konfigurasi | `configs/base.yaml` + `configs/classes.yaml` + satu berkas per model |
| Versi | `requirements.txt` dipatok; versi terpakai dicatat di `run_info.json` |
| Data | Daftar file per split + hash SHA-256 disimpan di `results/splits/`; dicek tiap run |
| Hasil | `results/runs/<model>/seed<k>/` tidak diedit manual; laporan dibangun ulang |
| Naskah | Angka di paper diisi otomatis dari hasil mentah oleh skrip |

## 11. Arsitektur perangkat lunak

```
FloodNet-Segmentation/
├── CLAUDE.md                  aturan permanen (ringkasan §4)
├── README.md                  pasang, unduh data, jalankan, definisi eksperimen
├── pyproject.toml             paket `floodnet_seg` + perintah `floodnet`
├── requirements.txt
├── configs/
│   ├── base.yaml              data, latih, augmentasi, evaluasi, statistik, laporan
│   ├── classes.yaml           ID → nama, kelompok, warna (diisi setelah verifikasi data)
│   └── models/                m1_unet_r34.yaml, m2_deeplab_r50.yaml, m3_deeplab_r34.yaml
├── data/                      (gitignore) raw/, cache/1024x768/
├── src/floodnet_seg/
│   ├── config.py
│   ├── data/                  integrity.py, splits.py, cache.py, dataset.py, transforms.py
│   ├── models/                factory.py, losses.py (CE + Dice multikelas, ignore_index)
│   ├── training/              trainer.py (AMP, warmup+cosine, early stop, resume), predict.py
│   ├── evaluation/            metrics.py (confusion matrix), stats.py, efficiency.py
│   ├── reporting/             tables.py, figures.py, summary.py
│   ├── utils/                 runtime.py (seed, device, info sistem), synthetic.py (data uji 10 kelas)
│   └── cli.py
├── tests/                     pytest (§11.1)
├── docs/
│   ├── PRD.md, PENJELASAN.md, KAJIAN_PUSTAKA.md
│   └── paper/                 AICT_Paper_Template.docx, references.json (salinan proyek lama), build_paper*.py, figures/
├── notebooks/train_colab.ipynb   opsional
└── results/                   (gitignore kecuali ringkasan kecil)
```

### 11.1 Pengujian (pytest)

| Tes | Yang dicek |
|---|---|
| `test_integrity` | Mask berukuran beda, nilai kelas asing, foto tanpa mask terdeteksi (data sintetis) |
| `test_transforms` | Foto & mask berubah sinkron; label tetap integer kelas; padding = ignore_index |
| `test_losses` | CE+Dice benar pada contoh kecil; ignore_index diabaikan |
| `test_metrics` | mIoU, IoU per kelas, Dice, pixel accuracy pada confusion matrix buatan tangan |
| `test_stats` | Holm & Wilcoxon cocok dengan SciPy; rank-biserial pada contoh tangan |
| `test_models` | M1–M3 menghasilkan 10×H×W untuk masukan 512×512 dan 1024×768 |
| `test_smoke` | `floodnet all --smoke` jalan ujung ke ujung pada data sintetis 10 kelas |

## 12. Antarmuka perintah (CLI)

```bash
floodnet config                             # muat & validasi configs/, ringkasan + hash (ditambah 1.1)
floodnet check                              # integritas data, statistik kelas, daftar split
floodnet cache                              # resize 4000×3000 → 1024×768 (sekali)
floodnet train --model m1_unet_r34 --seed 42
floodnet train --all                        # 9 run sesuai urutan §8
floodnet status                             # run mana yang sudah selesai
floodnet evaluate                           # metrik test dari checkpoint terbaik
floodnet efficiency
floodnet report                             # tabel, statistik, grafik, RINGKASAN.md
floodnet all --smoke                        # uji jalur cepat → results_smoke/
```

## 13. Luaran eksperimen

### 13.1 Tabel

| Tabel | Isi |
|---|---|
| T1 Utama | M1, M2, M3: mIoU (± sd seed, CI), mean Dice, pixel accuracy, mean class accuracy |
| T2 Per kelas | IoU 10 kelas untuk M1, M2, M3 (+ selisih) |
| T3 Statistik | 3 perbandingan: selisih, CI, menang/kalah per foto, p Holm, r |
| T4 Efisiensi | Parameter, GFLOPs, latensi GPU/CPU, waktu latih |
| T5 Kasus gagal | 5 foto terburuk per model + dugaan penyebab |
| T6 Data | Jumlah foto per split, frekuensi piksel per kelas |
| T7 Literatur | Angka baseline FloodNet dari paper lain + catatan perbedaan protokol |

### 13.2 Grafik

| Grafik | Isi |
|---|---|
| G1 | Diagram alur & arsitektur M1/M2 (Gambar 1 paper) |
| G2 | Distribusi piksel per kelas (ketidakseimbangan kelas) |
| G3 | Batang IoU per kelas M1 vs M2 vs M3 |
| G4 | Confusion matrix ternormalisasi M1 dan M2 |
| G5 | Kurva loss & mIoU val per epoch |
| G6 | Contoh prediksi berwarna: foto, GT, M1, M2 |
| G7 | Akurasi vs latensi |
| G8 | Kasus gagal |

## 14. Paper

| Item | Nilai |
|---|---|
| Template | AICT (`docs/paper/AICT_Paper_Template.docx`), bahasa Inggris + draf Indonesia |
| Judul usulan | *U-Net Versus DeepLabV3+ for Multi-Class Semantic Segmentation of Post-Flood UAV Imagery on FloodNet* |
| Judul Indonesia | *U-Net versus DeepLabV3+ untuk Segmentasi Semantik Multikelas Citra UAV Pascabanjir pada FloodNet* |

Struktur: Abstrak (150–250 kata) → 1 Pendahuluan → 2 Penelitian Terkait (2.1 segmentasi banjir dari UAV & FloodNet,
2.2 U-Net vs DeepLab pada data banjir/air, 2.3 kelas tidak seimbang & praktik evaluasi, 2.4 celah) → 3 Metodologi
(3.1 kerangka G1, 3.2 rumus loss & metrik, 3.3 dataset, 3.4 metrik, 3.5 setup) → 4 Hasil & Pembahasan (4.1 utama,
4.2 per kelas & confusion, 4.3 kontrol encoder, 4.4 efisiensi, 4.5 visual & galat, 4.6 pembahasan + literatur) →
5 Kesimpulan → penutup.

Aturan referensi (template AICT): ≥ 50 entri; ≥ 70% jurnal peer-review; ≥ 70% jurnal terbit 2023–2026; sitasi diri
≤ 15%; format IEEE. Metadata diverifikasi via Crossref (DOI, volume, halaman). `references.json` dari proyek lama boleh
dipakai ulang untuk rujukan yang relevan (FloodNet, U-Net, DeepLabV3+, segmentasi banjir UAV, statistik), lalu ditambah
pencarian baru khusus FloodNet multikelas dan kelas tidak seimbang. Matriks masalah–metode–hasil ditulis di
`docs/KAJIAN_PUSTAKA.md` sebelum naskah.

## 15. Dokumentasi dan bahan belajar

`docs/PENJELASAN.md`, bahasa Indonesia sederhana dengan analogi:

1. Konsep: segmentasi biner vs multikelas; softmax & argmax; U-Net; DeepLabV3+ (atrous, ASPP); ResNet-34 vs ResNet-50;
   transfer learning; Cross Entropy & Dice; mIoU, IoU per kelas, Dice, pixel accuracy; confusion matrix;
   ketidakseimbangan kelas; Wilcoxon & Holm.
2. Alur proyek dari unduh data sampai paper.
3. Penjelasan fungsi inti baris demi baris (dataset & augmentasi, loss, loop latih, metrik, statistik).
4. Cara membaca setiap tabel dan grafik.
5. Jawaban RQ1–RQ5 dengan angka.
6. Pertanyaan yang mungkin muncul saat presentasi + jawabannya.

## 16. Fase kerja dan kriteria selesai

| Fase | Pekerjaan | Kriteria selesai |
|---|---|---|
| F0 | Baca PRD, konfirmasi keputusan §17 dengan penulis | Keputusan dikunci |
| F1 | Kerangka: pyproject, CLAUDE.md, config, CLI, venv, pytest kosong, git + repo GitHub private baru | `pytest` lulus; `floodnet --help` jalan |
| F2 | Data: penulis mengunduh; `check` (integritas, ID kelas, jumlah split) → isi `classes.yaml`; `cache` | `RINGKASAN_DATA.md`; ID kelas terverifikasi |
| F3 | Model, loss, augmentasi, trainer, metrik, prediksi | `floodnet all --smoke` lulus di Mac |
| F4 | Statistik, efisiensi, laporan, grafik | Smoke report lengkap |
| F5 | Notebook/skrip GPU + push; training 9 run di GPU | 9/9 run selesai, `floodnet status` hijau |
| F6 | `floodnet report` pada hasil nyata | `RINGKASAN.md` menjawab H1–H5 |
| F7 | Kajian pustaka + verifikasi referensi | ≥ 50 rujukan memenuhi §14 |
| F8 | Naskah Inggris + draf Indonesia | Docx lolos cek aturan template |
| F9 | `PENJELASAN.md` | Lengkap sesuai §15 |
| F10 | Rilis: README final, repo publik saat paper dikirim | Repo bisa di-clone dan dijalankan ulang |

## 17. Keputusan (default berlaku kecuali diubah penulis di F0)

| # | Keputusan | Default | Alasan |
|---|---|---|---|
| K1 | Model utama | M1 U-Net-R34 vs M2 DeepLabV3+-R50 | Rencana penulis |
| K2 | Bobot awal | ImageNet | Rencana penulis |
| K3 | Run kontrol M3 (DeepLabV3+-R34) | **Ikut** | Tanpa ini, selisih M1–M2 tidak bisa dipisah antara decoder vs encoder |
| K4 | Jumlah seed | **3** (minimal 1 bila GPU terbatas) | Mengurangi efek kebetulan; sd antar-seed dilaporkan |
| K5 | Bobot kelas di CE | **Tidak** | Rencana penulis (CE + Dice); Dice sudah membantu kelas kecil |
| K6 | Resolusi | Cache 1024×768, latih crop 512, evaluasi 1024×768 | Kompromi akurasi–biaya; dicatat di paper |
| K7 | Split | Resmi train/val/test | Sebanding dengan literatur |
| K8 | Tempat training | GPU NVIDIA milik penulis, sama untuk semua run | Waktu & latensi sebanding |
| K9 | Repo | GitHub baru, private selama pengerjaan | Proyek baru |
| K10 | Bahasa naskah | Inggris + draf Indonesia | Template AICT |

## 18. Risiko

| Risiko | Mitigasi |
|---|---|
| ID kelas di mask beda dari README | Diperiksa di F2; berhenti dan tanya bila ada nilai asing |
| Unduhan Dropbox besar/terputus | Penulis mengunduh ulang; cek jumlah file vs §5.3 |
| VRAM tidak cukup untuk DeepLabV3+-R50 batch 8 | Batch 4 + AMP; dicatat untuk semua model |
| Training 9 run terlalu lama | Urutan seed 42 dulu untuk ketiga model; seed lain menyusul |
| Kelas kecil (Vehicle, Pool) IoU sangat rendah | Dilaporkan per kelas; dibahas sebagai keterbatasan |
| Resolusi 1024×768 menghapus detail kecil | Disebut di paper; opsional evaluasi resolusi penuh pada subset |
| Sesi chat ditutup saat training | `nohup` + resume |
| Disk penuh | Cache 1024×768 (JPEG/PNG) jauh lebih kecil dari asli; asli boleh dihapus setelah cache bila perlu |

## 19. Glosarium

| Istilah | Arti |
|---|---|
| Segmentasi multikelas | Setiap piksel diberi satu dari 10 label |
| Softmax / argmax | Ubah 10 skor menjadi peluang / pilih kelas dengan peluang tertinggi |
| mIoU | Rerata IoU semua kelas |
| Confusion matrix | Tabel kelas asli vs kelas tebakan |
| ignore_index | Label piksel yang tidak dihitung (mis. padding) |
| ASPP | Beberapa konvolusi atrous dengan jangkauan berbeda dijalankan bersamaan untuk konteks multi-skala |
| Seed | Angka awal pengacak; beda seed = beda urutan acak pelatihan |

## 20. Catatan perubahan

| Tanggal | Versi | Perubahan |
|---|---|---|
| 14 Des 2026 | 1.0 | Dokumen awal: pindah dari Flood Area Segmentation (biner) ke FloodNet (10 kelas); U-Net-R34 vs DeepLabV3+-R50 + kontrol DeepLabV3+-R34 |
| 14 Des 2026 | 1.1 | F0: keputusan K1–K10 disetujui penulis dengan nilai default. Penyesuaian teknis yang disetujui di F0 (tidak mengubah §17, sebelum ada hasil apa pun): **A** lokasi data `data/FloodNet/FloodNet-Supervised_v1.0/` (sudah diekstrak penulis; tidak dipindah); **B** training latar di Windows memakai `Start-Process` + log + resume sebagai pengganti `nohup` (versi `nohup` tetap disediakan untuk Linux/Mac); **C** batch 4 untuk ketiga model karena GPU training RTX 4050 Laptop 6 GB (aturan §7.1: < 12 GB → 4); **D** pengembangan & smoke test di laptop Windows yang sama (Python 3.13.7, PyTorch 2.14.1 + CUDA 13.0), kode memilih perangkat otomatis CUDA → MPS → CPU sehingga tetap jalan di Mac M4. F1: ditambah perintah `floodnet config` (validasi + hash konfigurasi). Catatan: rate ASPP 12/24/36 (bawaan smp) berbeda dari 6/12/18 di paper DeepLabV3 untuk output stride 16; dipertahankan sesuai §6 dan disebut di paper |
| 14 Des 2026 | 1.2 | **F2, temuan data** (sebelum training apa pun; tidak mengubah §17). (1) Jumlah split cocok README (1.445/450/448), tidak ada pasangan rusak; nilai mask = {0..9}. (2) **ID kelas**: 0 Background, 1 Building Flooded, 2 Building Non-Flooded, 3 Road Flooded, 4 Road Non-Flooded, 5 Water, 6 Tree, 7 Vehicle, 8 Pool, 9 Grass. ID 1–9 berbukti kuat (rantai ID → warna mask berwarna resmi → palet resmi); ID 0 lewat eliminasi + catatan versi dataset karena mask berwarna resmi tidak konsisten untuk ID 0. (3) **Kebisingan label resmi**: sebagian wilayah ID 0 (Background) adalah badan air (mis. train 7737, test 7450); label resmi **tidak diubah** agar sebanding dengan literatur → dibahas sebagai keterbatasan, IoU Background ditafsirkan hati-hati. (4) **EXIF**: 57 foto bertag Orientation = 3 (180°); mask sejajar dengan foto **setelah** rotasi EXIF (47 jelas, 2 positif palsu skor otomatis diperiksa mata) → semua pembacaan foto menerapkan rotasi EXIF (`data/imageio.py`). (5) Mask berwarna resmi (`ColorMasks`) berukuran 1024×1024 dan tidak selalu sama dengan mask label (±15% foto) → hanya dipakai sebagai cek silang, bukan label. (6) Kriteria cek silang diganti dari "≥ 90% piksel sewarna" ke "warna pilihan > 50% foto" setelah terlihat mask berwarna tidak sempurna (kriteria verifikasi data, bukan pemilihan model). (7) 7 pasangan foto mirip antar-split (frame drone berurutan, mis. train 6332 ~ val 6331); split resmi dipertahankan (K7), dilaporkan sebagai potensi kebocoran ringan. (8) Ketidakseimbangan kelas: Grass ±55% piksel, Vehicle & Pool masing-masing ±0,2% |
| 14 Des 2026 | 1.3 | **F3, detail teknis** (tidak mengubah §17; ditetapkan sebelum training): (1) Nilai yang sebelumnya implisit kini di `base.yaml`: sigma blur Gauss 0,1–2,0 piksel, interpolasi foto saat skala acak = linear, penghalus Dice = 1, jumlah proses pemuat data (bagian `loader`). (2) Dice dirata-rata atas kelas yang ada di label batch; CE & Dice dihitung di float32 walau model berjalan AMP. (3) Batch latih terakhir yang tidak penuh dibuang (`drop_last`), karena BatchNorm di cabang pooling ASPP gagal pada batch 1; batch minimal 2. (4) Augmentasi ditentukan oleh (seed, epoch, indeks foto) → bisa diulang persis dan tahan lanjut-run. (5) `last.pt` dihapus setelah run selesai (hemat disk; `best.pt` dipertahankan). (6) `floodnet evaluate` menolak berjalan sebelum ke-9 run selesai dilatih (penegakan "test sekali di akhir"); `--partial` hanya untuk pengecualian yang dicatat. (7) cuDNN benchmark aktif: hasil GPU tidak bit-identik antar-ulangan walau seed sama; variasi ini termasuk dalam sd antar-seed. Di CPU, lanjut-run terbukti identik dengan run tanpa putus (pytest). (8) **Pemuat data sendiri** (`data/loader.py`) menggantikan `DataLoader` PyTorch: di Windows tiap proses pemuat yang mengimpor PyTorch memesan ±1,5 GB memori virtual (DLL CUDA) dan OpenBLAS ±0,6 GB lagi; batas memori virtual laptop (27 GB, sisa ±5,5 GB saat menganggur) terlampaui → `WinError 1455`. Proses pemuat kini tanpa PyTorch dan OpenBLAS 1 thread: ±0,03 GB per proses. Isi & urutan batch identik berapa pun jumlah prosesnya (pytest). Jumlah proses dipilih dari pengukuran: 3 latih, 2 val |
| 15 Des 2026 | 1.4 | **F5, pelaksanaan training** (tidak mengubah §17; test belum disentuh). (1) 9/9 run selesai dilatih di RTX 4050 Laptop 6 GB, satu proses `floodnet train --all` tanpa putus 14 Des 19.26 → 15 Des 13.57 (±18,5 jam; 1,6–2,4 jam per run, ±80–100 detik per epoch). Semua run: commit kode `dc458b8` tanpa perubahan lokal, hash konfigurasi `445517570d1f`, tidak ada lanjut-run. (2) **Penyimpangan prosedur**: training dijalankan penulis langsung di terminal VS Code, bukan lewat `scripts/train_windows.ps1` (`Start-Process`, aturan keras #7); karena tidak ada gangguan, hasil tidak terpengaruh. (3) Alasan berhenti: early stopping (patience 20) pada M1-s43 (epoch 78), M2-s42 (epoch 100, tepat saat patience habis), M2-s44 (79), M3-s44 (74); lainnya mencapai `max_epochs` 100. M1-s42/s44 dan M3-s43 mencapai mIoU val terbaik di epoch 95–96 (akhir jadwal cosine); kenaikan pada 20 epoch terakhir ≤ +0,014 (M1-s44), lainnya ≤ +0,007 → dianggap sudah mendatar. (4) mIoU val terbaik (hanya untuk memilih checkpoint, bukan hasil akhir): M1 0,696/0,672/0,695; M2 0,736/0,736/0,730; M3 0,724/0,720/0,716 (seed 42/43/44). M1-s43 lebih rendah dari dua seed lain; dilaporkan apa adanya. (5) Pada M2/M3 loss val naik lagi setelah titik terendahnya sementara mIoU val datar (model makin yakin pada sebagian piksel yang salah); checkpoint tetap dipilih dari mIoU val (§7). (6) Peringatan PyTorch `lr_scheduler.step() before optimizer.step()` (terlihat di log uji skrip; log run sungguhan tidak disimpan ke berkas karena dijalankan di terminal): GradScaler (AMP) melewati langkah optimizer pertama karena skala awal terlalu besar; efeknya dapat diabaikan. (7) `floodnet evaluate` (test) dijalankan **setelah** F4 selesai, agar kode statistik & laporan terkunci sebelum angka test terlihat |
| 15 Des 2026 | 1.5 | **F4, statistik & laporan** (tidak mengubah §17; seluruhnya ditetapkan **sebelum** hasil test dilihat: belum ada `floodnet evaluate` pada data asli). (1) Kunci config baru: `stats.bootstrap_seed: 0` (CI bisa diulang persis); `report.n_examples: 4`, `report.example_seed: 42`, `report.n_confused_pairs: 5`, `report.figure_dpi: 150`. Hash konfigurasi berubah (`445517570d1f` → `824a11e02771`) hanya karena bagian `stats`/`report`; sidik jari training tidak memuat bagian itu, jadi ke-9 run tetap sah. (2) Rincian §9.2: mIoU model = rerata mIoU per seed (confusion matrix gabungan semua foto test per run), sd antar-seed ddof = 1; CI 95% = bootstrap persentil 2000× atas foto test, **resampel yang sama** dipakai semua model (berpasangan) sehingga CI selisih sah; Wilcoxon dua sisi pada mIoU per foto (rerata seed per foto), selisih nol dibuang, p eksak bila ≤ 50 pasangan tanpa kembar, selain itu pendekatan normal; Holm atas 3 perbandingan §8; ukuran efek rank-biserial. Selisih IoU per kelas + CI bootstrap dilaporkan deskriptif. (3) Efisiensi §9.3: GFLOPs via `torch.utils.flop_counter` (1 MAC = 2 FLOP), latensi median [kuartil] 5 pemanasan + 30 ulangan, batch 1, 1024×768, GPU dengan AMP dan CPU fp32; bobot acak + masukan nol (tidak memakai data test). (4) **Aturan jawaban H1–H5** (ditulis di `reporting/summary.py`): H1 = Wilcoxon M2 vs M1 setelah Holm (signifikan + arah); H2 = CI bootstrap |Δ M3−M1| − |Δ M2−M1| (< 0 seluruhnya → didukung, > 0 → tidak, memuat 0 → tidak dapat disimpulkan); H3 = selisih IoU U-Net − tiap DeepLabV3+ pada kelompok `small_object` (Vehicle, Pool), deskriptif; "tepi jalan" di §2.3 tidak diukur karena tidak ada metrik tepi di §9; H4 = berapa dari kelas Vehicle, Pool, Building Flooded, Road Flooded masuk 4 kelas ber-IoU terendah, ditambah porsi kebocoran tergenang ↔ tidak tergenang; H5 = parameter, GFLOPs, latensi GPU & CPU M2 dibanding M1. (5) Contoh G6 dipilih otomatis merata menurut peringkat mIoU per foto (bukan dipilih tangan); kasus gagal T5/G8 = 5 foto ber-mIoU terendah per model, kolom dugaan penyebab diisi penulis di F6. (6) `floodnet all` (bukan smoke) kini juga menjalankan efisiensi + laporan setelah evaluasi |
| 15 Des 2026 | 1.6 | **F6, hasil test** (tidak mengubah §17; aturan jawaban H1–H5 tetap seperti v1.5). (1) Urutan pada kode commit `e3c0fd1`: `floodnet efficiency` (GPU menganggur; aplikasi latar seperti Steam/Epic/NVIDIA Overlay masih terbuka, sebaran kuartil latensi sempit) → `floodnet evaluate` **sekali** untuk 9/9 run → `floodnet report`. (2) mIoU test (rerata 3 seed ± sd, CI 95%): M1 0,657 ± 0,011 [0,639; 0,675]; M2 0,703 ± 0,011 [0,676; 0,729]; M3 0,692 ± 0,012 [0,666; 0,717]. Semua ±0,03 di bawah mIoU val, urutan model sama. (3) Uji (448 foto, Holm): M2−M1 +0,046 [0,028; 0,065], r = 0,60; M3−M1 +0,035 [0,018; 0,053], r = 0,49; M2−M3 +0,012 [0,005; 0,018], r = 0,23; ketiganya p Holm < 0,001. (4) Status hipotesis menurut aturan: H1 didukung; H2 didukung (selisih decoder 0,035 < selisih M1–M2 0,046) — catatan tafsir: bila efek decoder dan encoder sama-sama positif, H2 otomatis terpenuhi, jadi temuan yang lebih informatif adalah uraian selisih: decoder ±75% (0,035), encoder ±25% (0,012); H3 sebagian (U-Net +0,011 di Pool, −0,023 di Vehicle vs M2; kecil); H4 sebagian (kelas tersulit Background 0,21, lalu Road Flooded, Vehicle, Pool; Building Flooded tidak; kebocoran tergenang ↔ tidak tergenang hanya 2–3% piksel); H5 didukung (M2 vs M1: parameter 1,09×, GFLOPs 1,16×, latensi GPU 1,10×, CPU 1,59×). (5) **Analisis eksploratif, setelah test dilihat** (bukan bagian aturan, tidak mengubah status H): tanpa kelas Background (label bising, lihat v1.2) mIoU 9 kelas M1 0,7245, M2 0,7450, M3 0,7383; selisih M2−M1 turun dari +0,046 ke +0,021 → ±setengah keunggulan M2 berasal dari Background (IoU M1 0,05 vs M2 0,33), sisanya terutama Road Flooded dan Water. (6) M3 paling cepat di GPU (15,7 ms vs M1 23,1 ms) walau GFLOPs setara; dugaan: decoder U-Net bekerja di resolusi tinggi (lalu lintas memori), belum diuji. (7) Kasus gagal T5: 8 foto unik; dugaan penyebab dicatat di `docs/catatan_kasus_gagal.yaml` (kunci baru `paths.failure_notes`, hanya teks, tidak memengaruhi angka; hash konfigurasi → `74aabbd71b87`, sidik jari training tidak berubah). Pola: label Background yang sebenarnya air (7450, 8784), galat label + silau (7743: ±¼ foto rumput dilabel Water), semak belukar tanpa kelas sendiri → Tree/Grass ambigu (7926, 7927), tanah berlumpur mirip air (8511), air keruh mirip jalan (10829), kelas kecil terlewat + tribun tak berlabel di foto hampir satu kelas (6594); dicek ulang pada foto 1024×768 dengan tumpangan label. (8) Legenda G3 dipindah ke luar plot (tampilan saja) |
| 15 Des 2026 | 1.7 | **F7, kajian pustaka & referensi** (tidak mengubah §17 maupun hasil). (1) Daftar rujukan kurasi `docs/paper/referensi.yaml`: 72 entri, tiap entri memuat bagian naskah, klaim yang dirujuk, dan sumber yang benar-benar dibaca (teks lengkap / abstrak / metadata). `scripts/verify_references.py` mengambil metadata Crossref (68 DOI, judul dicocokkan), menyusun format IEEE, dan mengecek aturan §14 → `docs/paper/CEK_REFERENSI.md`: 72 entri, jurnal 83%, jurnal 2023–2026 74% **dari semua entri** (tafsiran ketat), sitasi diri 0%. Ambang aturan di `configs/paper.yaml`. Abstrak cadangan dari OpenAlex bila Crossref kosong; cache tanggapan di `results/references/` (tidak di-commit). (2) Rujukan yang isinya tidak terbaca dikeluarkan (Wieland 2023, Zeng 2024, PIDNet-LW); Chowdhury 2021 dikeluarkan karena ternyata memakai HRUD, bukan FloodNet. (3) **T7** kini dibangun `floodnet report` dari `docs/paper/literatur_floodnet.yaml` (kunci baru `paths.literature`; hanya teks/angka literatur, sidik jari training tidak berubah) ditambah baris penelitian ini: mIoU 10 kelas dan 9 kelas tanpa Background (eksploratif, karena FloodNet asli & Khan 2023 melaporkan 9 kelas). Angka literatur hanya dari sumber yang terbaca; protokolnya berbeda (kelas, split, resolusi, val vs test) dan dicatat per baris. (4) `docs/KAJIAN_PUSTAKA.md`: matriks masalah–metode–hasil, perbedaan protokol, celah penelitian. **Catatan kebaruan**: Applied Geomatics 2026 (abstrak disalin penulis) sudah memakai ResNet-34 sama, 3 seed, dan Wilcoxon (data pertanian Vietnam, 6 kelas; hasil setara p > 0,23) → klaim kebaruan dipersempit ke: FloodNet 10 kelas bencana, uraian decoder vs encoder (R34 → R50), uji berpasangan per foto + bootstrap + Holm, efisiensi. IC2SDA 2025 (Kerkatou dkk., U-Net vs DeepLabV3+ di FloodNet) dibaca dari PDF yang diberikan penulis: keduanya ResNet-50, 256×256, satu run, hanya val (mIoU 0,377 vs 0,678), tanpa uji statistik → masuk T7; klaim kebaruan FloodNet tetap: multi-seed + uji berpasangan di test resmi, uraian decoder vs encoder, efisiensi inferensi (ditulis "sejauh penelusuran kami") |
| 15 Des 2026 | 1.8 | **F8, naskah paper** (tidak mengubah §17 maupun hasil). (1) Naskah Inggris `docs/paper/naskah_en.md` dan draf Indonesia `naskah_id.md` ditulis sebagai teks sumber; **tidak ada angka hasil yang diketik tangan**: placeholder `{{KUNCI|format}}` diisi dari CSV `floodnet report`, `configs/`, info efisiensi, dan analisis test (`paper/facts.py`). Sitasi `[@kunci]` dinomori menurut urutan sitasi pertama dan dipadatkan ([1–3]); daftar pustaka IEEE dari `references_verified.json` (format "art. no." kini huruf kecil sesuai contoh template). (2) `scripts/build_paper.py` membangun `results/paper/paper_en.docx` + `paper_id.docx` di atas template AICT memakai `zipfile` + XML bawaan Python: pemasangan `python-docx` ke `.venv` ditolak pengaman mode otomatis, jadi tidak ada dependensi baru. Halaman panduan dan isi contoh template dibuang; kop jurnal, gaya `*-AICT`, header (judul berjalan), dan footer dipertahankan. (3) Gambar paper bahasa Inggris 300 DPI di `results/paper/figures/`: G1 baru (alur + desain M1/M3/M2) dan G2–G8 versi Inggris (DPI laporan tetap 150; hanya salinan config paper yang memakai `manuscript.figure_dpi`). Enam tabel: setup, hasil utama, per kelas, uji statistik, efisiensi, literatur (T7). (4) Cek aturan template (`paper/checks.py`, ambang di `configs/paper.yaml` bagian `manuscript`) → `docs/paper/CEK_NASKAH.md`: judul ≤ 20 kata, abstrak 150–250 kata, 5–10 kata kunci urut abjad, pendahuluan 4–6 paragraf, penelitian terkait 2–4 subbagian, kesimpulan 2–3 paragraf, gambar/tabel disebut sebelum muncul, persamaan dirujuk, gambar ≥ 300 DPI, aturan §14 pada rujukan yang disitasi (72 disitasi; jurnal 83%; jurnal 2023–2026 74%), dan tidak ada sisa teks contoh. Kedua docx lulus; satu peringatan sengaja dibiarkan: nama, afiliasi, dan e-mail penulis masih placeholder untuk diisi penulis. (5) Struktur naskah mengikuti §14 (4.1–4.6). Analisis tanpa Background ditulis sebagai post hoc/eksploratif; laju ASPP 12/24/36 (bawaan smp) disebut eksplisit; dugaan penyebab M3 tercepat di GPU ditandai belum diuji |
| 15 Des 2026 | 1.9 | **F9, bahan belajar** (tidak mengubah §17 maupun hasil). `docs/PENJELASAN.md` memuat keenam butir §15: (1) konsep dengan analogi (biner vs multikelas, logit/softmax/argmax, encoder–decoder, U-Net, atrous & ASPP, ResNet-34 vs 50, transfer learning, CE & Dice, IoU/mIoU/Dice/akurasi, confusion matrix, ketimpangan kelas, train/val/test & seed, bootstrap, Wilcoxon/Holm/rank-biserial, augmentasi, AdamW, AMP, resume); (2) alur F0–F10 + aliran data; (3) kode inti baris demi baris (dataset & augmentasi, pembangun model, loss, loop latih, metrik, statistik), kutipan dicek sama dengan kode; (4) cara membaca T0–T7 dan G1–G8; (5) jawaban RQ1–RQ5 dengan angka dan status H1–H5, termasuk catatan analisis eksploratif tanpa Background; (6) 17 pertanyaan presentasi + jawaban. Seperti naskah F8, angka tidak diketik tangan: sumber `docs/penjelasan_sumber.md` berisi placeholder yang diisi `scripts/build_penjelasan.py` dari laporan (format desimal koma); jalur di `configs/paper.yaml` bagian `explainer` |
| 16 Des 2026 | 2.0 | **Revisi naskah pasca-review** (tidak mengubah §17, H1–H5, aturan jawabannya, maupun angka utama T0–T6; tidak ada training atau evaluasi test baru). Penulis mengisi nama anggota dan mengecek DOI, lalu meminta review independen. Setiap kritik diverifikasi terhadap data/kode. **Analisis eksploratif setelah test dilihat** (`configs/exploratory.yaml`, `scripts/analisis_eksploratif.py` → `results/exploratory/eksploratif.json`, fakta `E.*`; tidak memilih apa pun): (1) bootstrap hierarkis foto + seed: CI M2−M1 [0,023; 0,071], M3−M1 [0,013; 0,059], M2−M3 [−0,006; 0,032] → efek encoder belum terpisah dari variasi seed; (2) aturan kelas per foto (PRD §9.1, kelas di label ATAU prediksi) dibanding "hanya kelas di label": M3−M1 tidak lagi signifikan (p Holm 0,885), M2−M1 dan M2−M3 tetap; (3) tanpa Background: CI gabungan + Wilcoxon, ketiganya signifikan; (4) kebocoran: pembagian resmi per frame, 349/448 foto test punya frame tetangga ±1 di train (skornya justru lebih rendah); pHash 64 bit ≤ 8 / ≤ 10 bit membuang 13 / 26 foto, kesimpulan tetap; (5) resolusi asli: prediksi dinilai ulang pada mask asli, mIoU berubah ≤ 0,23 poin, selisih tetap; (6) ASPP 12/24/36 dengan potongan 512 (peta 32×32): tap luar-pusat cabang laju 36 seluruhnya di padding saat latih, bobotnya tetap = inisialisasi; dinolkan → mIoU val M2 +0,05–0,14, M3 +0,23–0,29 poin (efek head konservatif); (7) profil latensi: decoder U-Net 61% waktu M1 tetapi 39% GFLOPs, encoder berdilatasi M3 175 vs 115 GFLOPs; (8) 352 dari 2343 foto berukuran 4592×3072 (bukan semuanya 4000×3000); (9) kenaikan val terbesar pada 20 epoch terakhir 1,42 poin. **Perbaikan naskah:** "pre-registered" dihapus; waktu penetapan disebut jujur (H1–H5 + rencana statistik commit 585d596 sebelum training; aturan jawaban commit e3c0fd1 setelah training, sebelum test); "decoder" → "head DeepLabV3+" + jalur penguraian M1→M3→M2 tanpa interaksi; definisi mIoU per foto + dua estimand; Background "sebagian besar derau label" dilunakkan; "sekitar separuh" → "lebih dari separuh"; keterangan G4 (bukan seed 42, jumlah 3 seed); T2 ditambah kolom M3−M1; subbab baru 4.5 analisis sensitivitas (4.5/4.6 lama → 4.6/4.7); keterbatasan diperluas (jalur, 3 seed, BatchNorm batch 4, ASPP, pembagian per frame, label tidak diaudit). Kritik yang **ditolak** dengan bukti: evaluasi 1024×768 adalah keputusan K6 sejak v1.0 (bukan K7) dan diperiksa ulang pada resolusi asli; G4 memang gabungan seed; p persis (konvensi APA "< 0,001"); H3 tepi jalan sudah dibahas; kolom split T7 tidak ada (catatan [@khan] 70/30 latih/validasi ditambahkan, `eval_split` = val). DOI Holm (10.2307/4615733) tidak terdaftar di doi.org/Crossref → tetap URL JSTOR; DOI arXiv PyTorch ditambahkan. Nama/afiliasi/e-mail penulis di `docs/paper/penulis.local.yaml` (tidak di-commit, kunci `manuscript.authors_local`) |
| 16 Des 2026 | 2.1 | **Audit pra-pengumpulan naskah** (tidak mengubah §17, H1–H5, maupun angka). Enam pemeriksa independen (angka, template, klaim, paritas EN–ID, rujukan, integritas) + satu verifikator; 90 temuan, 34 dibantah, semua angka cocok dengan data. Diperbaiki: abstrak mendefinisikan mIoU/CI dan memberi label *post hoc*; CI porsi head bila seed ikut diambil ulang (36–115%) ikut dilaporkan; kalimat akhir abstrak/kesimpulan dilunakkan; celah riset ke-2 tidak lagi bertentangan dengan [@ic2sda2025]; klaim rujukan dibetulkan ([@aifloodsense2026], [@ingarss2025], [@kaushik], [@andrew], [@controlled2026], [@edgebench2026]); laju ASPP 6/12/18 dirujuk ke DeepLabV3+ [@chen2018] (bukan DeepLabv2); [@chandio] dihapus (DOI tidak standar); rumus rank-biserial dirujuk ke Kerby 2014 (diverifikasi Crossref); "skip di setiap skala" → empat tahap encoder (stride 2–16); 4.7: objek kecil (Vehicle vs Pool berlawanan arah) dan tafsir selisih literatur; pernyataan pendanaan + pengungkapan pemakaian AI generatif (Claude Code); pernyataan ketersediaan data dengan URL dataset dan akses kode atas permintaan selama penelaahan (repo masih privat); atribusi FloodNet pada G6/G8. Kode: tanda minus U+2212, label tabel ID, nama CPU, Tabel 3 "head/kedalaman encoder", T7 "n/r" untuk studi yang hanya dibaca abstraknya, gambar dirender 330 DPI (`figure_render_dpi`) dan tinggi maks. 215 mm (`figure_max_height_mm`, G8 tidak lagi melewati margin), metadata docx bawaan template dikosongkan. Masih harus diisi penulis: e-mail + tanda * penulis korespondensi, ORCID (opsional) |
| 31 Des 2026 | 2.2 | **Penyesuaian naskah dengan panduan penulisan mata kuliah** (tidak mengubah §17, H1–H5, data, maupun angka hasil). Ditambahkan: abstrak dwibahasa di tiap docx dengan jumlah data, tujuan, dan batas; tepat 5 kata kunci (irisan AICT 5–10 dan panduan 3–5); rumusan masalah RQ1–RQ5 (sudah ada di §2.2 sejak sebelum training) digabung dengan H1–H5, celah, tujuan, dan ruang lingkup di Pendahuluan; tabel penelitian terdahulu (`docs/paper/penelitian_terdahulu.yaml`: metode, data, hasil, keterbatasan); kondisi pengambilan data, asal label acuan, lisensi, dan pernyataan etika (dicek ke PDF paper FloodNet dan README resmi); rumus presisi, recall, F1, akurasi piksel; alasan tanpa k-fold; lima skenario uji; FPS dan penjelasan bahwa latensi tidak termasuk pemuatan model; implikasi praktis; kesimpulan yang menjawab RQ1–RQ5 + saran konkret; tautan repositori. **Metrik tambahan pasca-test:** presisi, recall, dan F1 makro/per kelas dihitung dari confusion matrix test yang sudah tersimpan (tanpa evaluasi ulang, tidak dipakai untuk memilih apa pun; recall makro = rerata akurasi kelas dan F1 = Dice yang sudah dilaporkan; hanya presisi yang baru, dan ini ditulis terbuka di naskah 3.4). Tata letak: placeholder kop jurnal (Vol./ISSN/DOI) dan tanggal dihapus, istilah asing miring otomatis di naskah Indonesia, tabel kecil tidak terpotong halaman, label G1 "head effect". Belum diisi penulis: penulis korespondensi + kontribusi tiap penulis (`penulis.local.yaml`). Panduan itu disusun dari review paper tugas sebelumnya (deteksi/pengenalan wajah); menurut penulis (31 Des 2026) yang diikuti hanya aspek penilaiannya, sedangkan butir khusus wajah tidak berlaku untuk paper segmentasi ini |
| 31 Des 2026 | 2.3 | **Klaim kebaruan dan studi terdekat dibetulkan** setelah verifikasi pustaka dari luar (tidak mengubah §17, H1–H5, data, maupun hasil; T0–T6 identik setelah `floodnet report` diulang, hanya T7 literatur bertambah). Yang salah di naskah v2.2: [@ic2sda2025] disebut "satu-satunya" perbandingan FloodNet dengan encoder yang sama. Ternyata [@hernandez] (sudah dikutip untuk hal lain) dan [@aydin2026] juga; Aydin bahkan melatih tiga konfigurasi yang sama dengan M1, M2, M3 (54,99 / 64,46 / 68,87%, split acak 70/15/15, tanpa seed ganda atau uji statistik). Tiga seed ([@wutao2026]) dan uji berpasangan ([@preetha], di validasi, skor baseline dari artikel lain) di FloodNet juga sudah ada. Klaim sekarang: kebaruan pada **gabungan**, bukan tiap unsur. Ditambah: 2 rujukan (74 disitasi, lolos Crossref), 3 baris Tabel 1, 3 baris Tabel 8, perbandingan dengan Aydin di 4.7 (head searah, encoder berlawanan), kepanjangan GFLOPs/SAR/DEM/UAS/SAM/EXIF/AMP/IoU/CE. Sumber dibaca: PDF Aydin (dari penulis), teks lengkap Preetha, Wu & Tao, dan Hernández. Catatan: `data/FloodNet` (data mentah) tidak ada lagi di laptop sejak 20 Des 2026; cache 1024×768 dan 9 checkpoint lengkap, hanya analisis resolusi asli yang butuh data mentah |
