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
| ≥ 50 entri | 72 | ya |
| ≥ 70% artikel jurnal peer-review | 60/72 = 83% | ya |
| ≥ 70% jurnal terbit 2023–2026 | 53/72 = 74%, dihitung terhadap **semua** entri (tafsiran ketat) | ya |
| Sitasi diri ≤ 15% | 0%; isi `self_authors` di `configs/paper.yaml` bila penulis punya paper sendiri | ya |
| Format IEEE + verifikasi Crossref | 68 entri ber-DOI dicek ke Crossref (judul cocok); 4 manual tanpa DOI Crossref (Holm, AdamW, PyTorch, smp) | ya |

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
| Kerkatou 2025 (IC2SDA, konf.) | Segmentasi semua komponen adegan banjir | U-Net dan DeepLabV3+ **sama-sama ResNet-50**, FloodNet 10 kelas, 256×256, CE, AdamW, ±60 epoch, satu run | Hanya val: mIoU 0,377 vs 0,678; recall Vehicle 3% vs 37,6%; overfitting terutama DeepLabV3+; ada inkonsistensi internal (398 vs 1.445 foto latih; teks grafik U-Net 0,50–0,54 vs tabel 0,377) | teks lengkap (PDF) |
| INGARSS 2025 (konf.) | Objek kecil terlewat; tergenang ↔ tidak tertukar | U-Net + optimasi hiperparameter metaheuristik (GOA) | GOA-U-Net terbaik (angka tak ada di abstrak) | abstrak |
| RescueNet 2023 | Dataset bencana hanya anotasi bangunan | Dataset UAV Hurricane Michael, label piksel semua kelas | Benchmark model SOTA | abstrak |
| Sui 2025 (TDBOSegNet), Shi 2025 | Jalan/bangunan tergenang; anotasi mahal | ASPP + SAM; segmentasi interaktif berbasis prompt | Lebih baik dari pembanding di data UAV sendiri | abstrak |

### 2.2 U-Net vs DeepLabV3+ dan pengaruh encoder (bagian naskah 2.2)

| Rujukan | Masalah | Metode | Hasil | Sumber |
|---|---|---|---|---|
| Applied Geomatics 2026 (controlled2026) | Selisih akurasi sering dikaitkan ke arsitektur padahal backbone/split/jadwal latih berbeda | U-Net, DeepLabV3, DeepLabV3+, **semua ResNet-34**, split tetap, 3 seed (27 run), Wilcoxon; 372 tile UAV RGB pertanian Vietnam, 6 kelas; lalu pembobotan median-frequency & focal loss | Di CE setara: 0,706 / 0,708 / 0,712, semua p > 0,23. Kelas minoritas 15–26% terserap ke Vegetation (55% piksel). Rebalancing menaikkan recall, menurunkan presisi, mIoU tetap/turun. U-Net paling goyah antar-seed saat rebalancing | abstrak (disalin penulis) |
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
| Kerkatou 2025 (Tabel III) | U-Net-R50 / DeepLabV3+-R50 | 10 | val, satu run, 256×256 | 37,7 / 67,8 |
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
| Perbandingan U-Net vs DeepLabV3+ biasanya mengubah decoder dan encoder sekaligus, sehingga sumber selisih tidak diketahui | FloodNet asli dan Khan memakai backbone berbeda atau tidak disebut. Applied Geomatics 2026 dan Mahmoudnia sudah menyamakan encoder (ResNet-34), tetapi **hanya satu ukuran encoder** dan bukan data bencana | Desain dua langkah: M1 vs M3 (decoder, encoder sama) **dan** M3 vs M2 (encoder R34 → R50, decoder sama). Selisih total M2−M1 diurai: decoder ±75%, encoder ±25% (RQ3) |
| Studi U-Net vs DeepLab untuk banjir kebanyakan biner (air/banjir vs bukan) | Aini, Chandio, Karci, Shokati, Moghimi, Mahmoudnia | 10 kelas, termasuk pasangan tergenang/tidak tergenang (RQ1, RQ4) |
| Efisiensi jarang dilaporkan berdampingan dengan akurasi untuk FloodNet | Hanya FloodLens yang menyebut selisih 3 ms | Parameter, GFLOPs, latensi GPU dan CPU (RQ5) |
| Kebisingan label FloodNet jarang dibahas | Noisy annotation RS 2025, Imbalance RS 2026 (umum) | Analisis kasus gagal: Background yang sebenarnya air, semak tanpa kelas |

**Posisi terhadap paper paling mirip.**

- **Applied Geomatics 2026** (abstrak dibaca) adalah pembanding metodologi terdekat: ResNet-34 yang sama, split tetap, 3 seed, dan Wilcoxon. Klaim "pertama yang memakai seed ganda + uji statistik untuk U-Net vs DeepLab" **tidak boleh** dibuat. Perbedaan kita terhadap paper itu:
  1. Data dan tugasnya bencana banjir FloodNet, 10 kelas, dengan pasangan tergenang/tidak tergenang. Mereka memakai lahan pertanian dengan 6 kelas.
  2. Selain menyamakan encoder, kita juga mengganti ukuran encoder (R34 → R50), sehingga selisih bisa diurai menjadi bagian decoder dan bagian encoder.
  3. Uji statistik kita berpasangan per foto pada 448 foto test resmi, ditambah CI bootstrap dan koreksi Holm. Uji di abstrak mereka hanya disebut "pairwise Wilcoxon".
  4. Kita menyertakan efisiensi (parameter, GFLOPs, latensi GPU dan CPU).
- **Hasil yang kontras dan layak dibahas di 4.6.** Di data mereka, ketiga arsitektur setara (p > 0,23). Di FloodNet, DeepLabV3+ unggul signifikan (r = 0,60).
  - Dugaan: FloodNet punya objek multi-skala dan kelas yang sangat timpang (Grass ±55%, Vehicle/Pool ±0,2%). Sebagian keunggulan juga berasal dari Background yang bising (analisis eksploratif v1.6).
  - Pola serupa ada di kedua data: kelas mayoritas "menyerap" kelas lain. Di data mereka itu Vegetation; di data kita Grass/Tree dan Background.
  - Dugaan ini perlu ditulis sebagai dugaan, bukan temuan.
- **Kerkatou 2025 (IC2SDA)** adalah satu-satunya perbandingan U-Net vs DeepLabV3+ di FloodNet 10 kelas yang terbaca utuh (PDF dari penulis). Encodernya sama (ResNet-50), jadi selisihnya murni efek decoder. Bedanya dengan kita:
  1. Hanya satu run dan hanya angka **val**, tanpa test, tanpa sebaran antar-seed, tanpa uji statistik.
  2. Resolusinya 256×256, sedangkan kita crop 512 dari 1024×768 dan menguji di 1024×768. Objek kecil hampir hilang di 256, cocok dengan recall Vehicle U-Net 3% mereka.
  3. Selisih decoder mereka sangat besar (+0,30 mIoU val), sedangkan selisih decoder kita jauh lebih kecil (M3−M1 +0,035 di test, encoder R34) dan signifikan. Dugaan: resep latih atau resolusi rendah merugikan U-Net di studi mereka. Teks mereka sendiri menyebut val mIoU U-Net 0,50–0,54 di grafik, tidak cocok dengan tabel 0,377, sehingga angka 0,377 perlu dikutip hati-hati.
  4. Mereka tidak mengukur latensi, hanya waktu per epoch di Colab T4.

  Kesimpulannya, klaim kebaruan kita yang aman untuk FloodNet adalah: perbandingan U-Net vs DeepLabV3+ pertama yang (a) memakai beberapa seed dan uji statistik berpasangan pada test resmi, (b) mengurai efek decoder vs encoder, dan (c) melaporkan efisiensi inferensi. Tulis "sejauh penelusuran kami", karena literatur tidak bisa dijamin lengkap.

## 5. Yang masih perlu dicek penulis (akses kampus/PDF)

| Rujukan | Yang dicek |
|---|---|
| FloodNet versi IEEE Access 2021 | Apakah Tabel 4 sama dengan arXiv v1 (yang terbaca adalah arXiv) |
| Khan 2023 | Angka Tabel 3 dan set evaluasinya (dibaca lewat ringkasan, bukan PDF) |
| Applied Geomatics 2026 | Teks lengkap: rincian uji Wilcoxon (per tile atau per seed), efisiensi, dan latensi bila ada |
| Shaheen 2025, Preetha 2026, Asad 2023 | Jumlah kelas, split, dan angka per kelas (yang terbaca hanya abstrak) |
| Maier-Hein 2024 | Kutipan rekomendasi per-foto vs gabungan, untuk membela pilihan mIoU gabungan (§9.2) |

Setelah dicek, perbarui `literatur_floodnet.yaml` (kolom `source`) dan `checked` di `referensi.yaml`, lalu
jalankan ulang `python scripts/verify_references.py` dan `floodnet report`.

## Pembaruan 31 Desember 2026 (PRD §20 v2.3)

Pernyataan di atas bahwa Kerkatou 2025 adalah satu-satunya perbandingan dengan encoder yang sama **tidak berlaku lagi**. Studi FloodNet
yang juga memakai encoder yang sama: Hernández dkk. 2022 (PSPNet/DeepLabV3/U-Net × 3 encoder) dan Aydin dkk. 2026 (U-Net R34,
DeepLabV3+ R34 dan R50). Tiga seed sudah dipakai Wu & Tao 2026, dan uji berpasangan (di validasi) oleh Preetha dkk. 2026. Klaim kebaruan
yang aman adalah **gabungan**: banyak seed + uji berpasangan pada test resmi + penguraian head/encoder + efisiensi.
