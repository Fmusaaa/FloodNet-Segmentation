# Kajian Pustaka (F7)

Bahan untuk Bab 2 naskah (PRD §14) dan tabel T7. Dibuat **sebelum** naskah ditulis.

| Berkas | Isi |
|---|---|
| `docs/paper/referensi.yaml` | Daftar rujukan kurasi: DOI, judul harapan, bagian naskah, **klaim yang dirujuk**, dan sumber yang benar-benar dibaca |
| `scripts/verify_references.py` | Ambil metadata resmi dari Crossref, cocokkan judul, susun format IEEE, cek aturan template AICT |
| `docs/paper/CEK_REFERENSI.md` | Keluaran skrip: status aturan, daftar rujukan + klaim, daftar IEEE (jangan diedit manual) |
| `docs/paper/references_verified.json` | Metadata Crossref per rujukan (penulis, wadah, volume, nomor, halaman, tahun, DOI) |
| `docs/paper/literatur_floodnet.yaml` | Angka FloodNet dari paper lain → T7 di `floodnet report` |

Jalankan ulang: `python scripts/verify_references.py`. Kode keluar 1 bila ada DOI gagal, judul tak cocok, atau
aturan belum terpenuhi. Tanggapan mentah Crossref disimpan di `results/references/`, yang tidak di-commit karena memuat
abstrak berhak cipta.

## 1. Status aturan referensi (PRD §14)

| Aturan | Nilai | Lulus |
|---|---|---|
| ≥ 50 entri | 71 | ya |
| ≥ 70% artikel jurnal peer-review | 59/71 = 83% | ya |
| ≥ 70% jurnal terbit 2023–2026 | 52/71 = 73%, dihitung terhadap **semua** entri (tafsiran ketat) | ya |
| Sitasi diri ≤ 15% | 0%; isi `self_authors` di `configs/paper.yaml` bila penulis punya paper sendiri | ya |
| Format IEEE + verifikasi Crossref | 67 entri ber-DOI dicek ke Crossref (judul cocok); 4 manual tanpa DOI Crossref (Holm, AdamW, PyTorch, smp) | ya |

### Cara klaim dicek

Setiap rujukan punya kolom `checked` di `referensi.yaml`:

| Nilai `checked` | Arti |
|---|---|
| `teks lengkap (arXiv/ar5iv)` | Teks lengkap dibaca. Hanya untuk FloodNet asli. |
| `teks lengkap (ringkasan halaman, angka perlu dicek ke PDF)` | Halaman dibaca lewat alat ambil-web. Tabel gambarnya ikut diringkas, jadi angkanya harus dicocokkan lagi dengan PDF. Berlaku untuk Khan 2023. |
| `abstrak` | Klaim yang dirujuk dibatasi pada isi abstrak. Abstrak diambil dari Crossref, atau dari OpenAlex bila Crossref tidak memuatnya. |
| `metadata (karya metode baku ...)` | Rujukan metode standar: U-Net, DeepLabV3+, Wilcoxon, Holm, AdamW, PyTorch, smp. Dirujuk hanya untuk keberadaan metodenya. |

**Dikeluarkan dari daftar karena isinya tidak bisa dibaca sama sekali:**
- Wieland 2023 (RSE)
- Zeng 2024 (J. Hydrology)
- PIDNet-LW 2025
- *A controlled comparison of U-Net, DeepLabV3 and DeepLabV3+…* (Applied Geomatics 2026, DOI 10.1007/s12518-026-00828-6), tertutup login. Dibahas di §4.

**Dikeluarkan karena kurang relevan:**
- rujukan lama tentang medis/retak (Galiyev, Webster, Saifullah);
- Kaggle (Karim);
- kamera CCTV (Muhadi, Wang Y.);
- SAR lama (Bereczky, Lv);
- konferensi yang lemah (Sinha, Güçlü, Sea-ice loss);
- Chowdhury 2021: ternyata memakai dataset HRUD (Hurricane Michael), **bukan FloodNet**, sehingga tidak bisa dipakai sebagai pembanding.

## 2. Matriks masalah – metode – hasil

Hanya rujukan inti yang ditampilkan; daftar lengkap ada di `CEK_REFERENSI.md`. "Sumber" = apa yang dibaca.

### 2.1 Segmentasi banjir dari UAV dan FloodNet (bagian naskah 2.1)

| Rujukan | Masalah | Metode | Hasil | Sumber |
|---|---|---|---|---|
| Rahnemoonfar 2021 (FloodNet) | Dataset bencana dominan satelit beresolusi rendah | Dataset UAV Harvey 4000×3000; baseline ENet, DeepLabV3+, PSPNet (ResNet-101), resize 713×713, 9 kelas, split 70/30 | Test mIoU 42,61 / 61,53 / 79,69; kendaraan & kolam paling sulit, lalu bangunan/jalan tergenang | teks lengkap arXiv |
| Khan 2023 | Fitur multi-skala & konteks global hilang | U-shape Res-inception + bridge; CE + Dice; crop 512; 100 epoch; 9 kelas | U-Net 50,84, DeepLabv3+ 58,61, PSPNet 80,35, usulan 84,72 mIoU (set evaluasi tidak disebut) | ringkasan halaman |
| Asad 2023 (ICRAI) | CNN vs Transformer untuk kerusakan bencana | UNet, SegNet, PSPNet, DeepLabv3+, SegFormer di RescueNet & FloodNet | SegFormer terbaik: 82,22% di FloodNet | abstrak |
| Shaheen 2025 (SwinSegFormer) | Medan reseptif terbatas, komputasi tinggi | Encoder Swin hierarkis + decoder ringan | mIoU **val** 75,1% | abstrak |
| Preetha 2026 | Kondisi banjir rumit secara visual | Swin + decoder ringan, CLAHE, TTA, DenseCRF; 10 kelas; 224×224 | mIoU **val** 84,1% | abstrak |
| FloodLens 2026 (konf.) | Label mahal | UNet++ R34/EffNet-B4 + pseudo-label (>1000 foto tak berlabel); 10 kelas | mIoU val 0,77; R34 lebih cepat 3 ms | abstrak |
| IC2SDA 2025 (konf.) | Area tergenang vs tidak | U-Net vs DeepLabV3+ di FloodNet | Abstrak tanpa angka | abstrak |
| INGARSS 2025 (konf.) | Objek kecil terlewat; tergenang ↔ tidak tertukar | U-Net + optimasi hiperparameter metaheuristik (GOA) | GOA-U-Net terbaik (angka tak ada di abstrak) | abstrak |
| RescueNet 2023 | Dataset bencana hanya anotasi bangunan | Dataset UAV Hurricane Michael, label piksel semua kelas | Benchmark model SOTA | abstrak |
| Sui 2025 (TDBOSegNet), Shi 2025 | Jalan/bangunan tergenang; anotasi mahal | ASPP + SAM; segmentasi interaktif berbasis prompt | Lebih baik dari pembanding di data UAV sendiri | abstrak |

### 2.2 U-Net vs DeepLabV3+ dan pengaruh encoder (bagian naskah 2.2)

| Rujukan | Masalah | Metode | Hasil | Sumber |
|---|---|---|---|---|
| Mahmoudnia 2026 | Perbandingan arsitektur belum dibuat dalam kondisi yang setara | U-Net, U-Net++, DeepLabV3+, FPN, **semua ResNet-34**, protokol identik, badan air (biner) | DeepLabV3+ tertinggi (IoU 0,955) | abstrak |
| Karci 2026 | Model banjir terbaik belum jelas | UNet / SegNet / DeepLabV3+ × EfficientNet / ResNet | UNet-EfficientNet terbaik (IoU 0,927) | abstrak |
| Moghimi 2024 | Air sulit karena pantulan dan warna beragam | SAM, U-Net, DeepLabV3+, LinkNet, PSPNet, PAN (ResNet-50) | SAM fine-tune terbaik, lalu U-Net-R50 | abstrak |
| Shokati 2026 | Pemetaan banjir cepat dari citra udara | SAM vs U-Net R50/R101 | SAM prompt titik IoU 0,90 | abstrak |
| Natural Hazards Res. 2025 | Delineasi banjir UAS | DeepLabv3+ dengan R18, R50, MobileNetV2, Xception | ResNet-50 seimbang terbaik | abstrak |
| Kaushik 2026 | Model fondasi vs model klasik | Prithvi, Clay, DOFA vs U-Net, DeepLabv3+ | Selisih antarmodel hanya 2–5% | abstrak |
| Chen 2018 (DeepLab), Chen 2018 (V3+), Ronneberger 2015 | Konteks multi-skala vs detail spasial | ASPP + decoder ringan; skip connection | Dasar arsitektur M1–M3 | metadata/abstrak |

### 2.3 Kelas tidak seimbang dan praktik evaluasi (bagian naskah 2.3)

| Rujukan | Pokok yang dirujuk | Sumber |
|---|---|---|
| Milletari 2016; Yeung 2022; Terven 2025 | Loss Dice dan gabungan CE + Dice untuk ketimpangan kelas | abstrak |
| Imbalance RS 2026; Mamba-UAV-SegNet 2024 | Ketimpangan kelas, objek kecil, dan anotasi tidak lengkap di citra udara | abstrak |
| Maier-Hein 2024 (Metrics Reloaded) | IoU/Dice baku untuk segmentasi semantik kecuali struktur selalu kecil; selang kepercayaan untuk metrik | teks lengkap PMC (sebagian lewat ringkasan) |
| Reinke 2024 | Katalog jebakan metrik validasi | abstrak |
| Rainio 2024 | Memilih uji statistik untuk membandingkan model | abstrak |
| Åkesson 2024 | 50 seed nnU-Net: perbandingan model berdasarkan satu run tidak andal karena efek acak training | abstrak |
| Spasev 2026 (edge benchmark) | Contoh pelaporan 3 seed + latensi FP32/FP16 di perangkat tepi | abstrak |

## 3. T7: angka FloodNet di literatur vs penelitian ini

Tabel lengkap dibangun ulang oleh `floodnet report` → `results/report/tables/T7_literatur.csv` (bagian 8b
`RINGKASAN.md`). Ringkasannya (mIoU %):

| Sumber | Model | Kelas | Evaluasi | mIoU |
|---|---|---|---|---|
| FloodNet (Tabel 4) | ENet / DeepLabV3+ / PSPNet-R101 | 9 | test, split paper 70/30, 713×713 | 42,61 / 61,53 / 79,69 |
| Khan 2023 (Tabel 3) | U-Net / DeepLabv3+ / PSPNet / usulan | 9 | tidak disebut, 70/30, crop 512 | 50,84 / 58,61 / 80,35 / 84,72 |
| Asad 2023 | SegFormer | ? | ? | 82,22 |
| Shaheen 2025 | SwinSegFormer | ? | val | 75,1 |
| Preetha 2026 | Swin + DenseCRF + TTA | 10 | val, 224×224 | 84,1 |
| FloodLens 2026 | UNet++ EffNet-B4 semi-sup. | 10 | val | 77 |
| **Penelitian ini** | U-Net-R34 / DeepLabV3+-R50 / DeepLabV3+-R34 | 10 | **test resmi** (448), 3 seed | 65,67 / 70,31 / 69,15 |
| **Penelitian ini** (eksploratif) | idem | 9 (tanpa Background) | test resmi | 72,45 / 74,50 / 73,83 |

**Perbedaan protokol yang harus disebut di naskah (4.6):**

1. **Jumlah kelas.** FloodNet asli dan Khan melaporkan 9 kelas tanpa Background. Kita memakai 10 kelas resmi v1.0. Background adalah kelas tersulit kita (IoU 0,21) dan labelnya bising, sehingga angka 10 kelas pasti lebih rendah. Bandingkan memakai baris 9 kelas, yang sifatnya eksploratif.
2. **Split.** Paper lain memakai pembagian 70/30 sendiri atau tidak menyebutkannya. Kita memakai split resmi 1.445/450/448 dan **test hanya disentuh sekali**. Beberapa angka literatur adalah angka **val**, yang dipakai juga untuk memilih model, sehingga cenderung optimistis. Pada data kita, mIoU val ±0,03 di atas test.
3. **Resolusi.**

   | Sumber | Resolusi |
   |---|---|
   | FloodNet asli | 713×713 |
   | Khan 2023 | 512 |
   | Preetha 2026 | 224 |
   | Kita | crop 512 dari 1024×768, diuji di 1024×768 |

   Objek kecil seperti kendaraan dan kolam sangat sensitif terhadap resolusi.
4. **Jumlah ulangan.** Semua paper di atas melaporkan satu angka tanpa sebaran. Kita melaporkan rerata ± sd dari 3 seed ditambah CI bootstrap.
5. **Pasca-proses.** Preetha memakai DenseCRF dan TTA. Kita tidak memakai pasca-proses apa pun.
6. **Keanehan di sumber.**
   - Pada FloodNet asli, DeepLabV3+ (61,53) jauh di bawah PSPNet (79,69) dengan hiperparameter berbeda dan backbone yang tidak disebut. Itu bukan pembanding yang adil untuk DeepLabV3+.
   - Pada Khan 2023, PSPNet (80,35) juga jauh di atas U-Net dan DeepLabv3+, yang menunjukkan perbedaan resep latih antarbaseline.
   - Jadi angka DeepLabV3+ kita (74,50 untuk 9 kelas) yang lebih tinggi dari 61,53 **tidak boleh** diklaim "lebih baik dari paper asli". Protokolnya berbeda.

## 4. Celah penelitian (bagian naskah 2.4) dan posisi kontribusi

Yang terlihat dari literatur yang terbaca:

| Celah | Bukti | Jawaban penelitian ini |
|---|---|---|
| Hampir semua angka FloodNet berasal dari satu run, tanpa sebaran atau uji signifikansi, sering di set val | Semua baris T7 | 3 seed, uji Wilcoxon berpasangan per foto + Holm, CI bootstrap, test resmi sekali (RQ2) |
| Perbandingan U-Net vs DeepLabV3+ biasanya mengubah decoder dan encoder sekaligus, sehingga sumber selisih tidak diketahui | FloodNet asli dan Khan memakai backbone berbeda atau tidak disebut; Mahmoudnia memang menyamakan encoder, tetapi untuk badan air biner | Kontrol encoder M3 memisahkan efek decoder (±75%) dan encoder (±25%) (RQ3) |
| Studi U-Net vs DeepLab untuk banjir kebanyakan biner (air/banjir vs bukan) | Aini, Chandio, Karci, Shokati, Moghimi, Mahmoudnia | 10 kelas, termasuk pasangan tergenang/tidak tergenang (RQ1, RQ4) |
| Efisiensi jarang dilaporkan berdampingan dengan akurasi untuk FloodNet | Hanya FloodLens yang menyebut selisih 3 ms | Parameter, GFLOPs, latensi GPU dan CPU (RQ5) |
| Kebisingan label FloodNet jarang dibahas | Noisy annotation RS 2025, Imbalance RS 2026 (umum) | Analisis kasus gagal: Background yang sebenarnya air, semak tanpa kelas |

**Peringatan sebelum menulis klaim kebaruan di naskah.** Dua paper paling mirip **belum terbaca teks lengkapnya**:
- **IC2SDA 2025** — U-Net vs DeepLabV3+ di FloodNet.
- **Applied Geomatics 2026** — perbandingan terkendali U-Net/DeepLabV3/DeepLabV3+ multikelas pada citra UAV RGB. Belum diketahui apakah datasetnya FloodNet; paper ini tidak dimasukkan ke daftar.

Bisa jadi salah satunya sudah memakai banyak seed, uji statistik, atau encoder yang disamakan. Sebelum F8, penulis perlu membuka keduanya lewat akses kampus. Bila isinya tumpang tindih, klaim kebaruan dipersempit dan paper tersebut dirujuk sebagai pembanding.

## 5. Yang masih perlu dicek penulis (akses kampus/PDF)

| Rujukan | Yang dicek |
|---|---|
| FloodNet versi IEEE Access 2021 | Apakah Tabel 4 sama dengan arXiv v1 (yang terbaca adalah arXiv) |
| Khan 2023 | Angka Tabel 3 dan set evaluasinya (dibaca lewat ringkasan, bukan PDF) |
| IC2SDA 2025, Applied Geomatics 2026 | Protokol, angka, dan apakah tumpang tindih dengan kebaruan kita (lihat §4) |
| Shaheen 2025, Preetha 2026, Asad 2023 | Jumlah kelas, split, dan angka per kelas (yang terbaca hanya abstrak) |
| Maier-Hein 2024 | Kutipan rekomendasi per-foto vs gabungan, untuk membela pilihan mIoU gabungan (§9.2) |

Setelah dicek, perbarui `literatur_floodnet.yaml` (kolom `source`) dan `checked` di `referensi.yaml`, lalu
jalankan ulang `python scripts/verify_references.py` dan `floodnet report`.
