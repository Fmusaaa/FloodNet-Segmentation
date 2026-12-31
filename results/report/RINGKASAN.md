# Ringkasan Hasil Eksperimen FloodNet

> Dibuat otomatis oleh `floodnet report`. Jangan diedit manual; jalankan ulang perintahnya.
> Waktu: 2026-12-31T18:49:48+07:00 · hash konfigurasi `d52e9d72b613` · test lengkap: ya

## 1. Status run dan pelatihan

| Model | Seed | Status | Epoch | Epoch terbaik | mIoU val terbaik | Alasan berhenti | Waktu latih (jam) | Detik/epoch |
|---|---|---|---|---|---|---|---|---|
| M1 m1_unet_r34 | 42 | dievaluasi | 100 | 95 | 0.6961 | max_epochs | 2.22 | 80.0 |
| M2 m2_deeplab_r50 | 42 | dievaluasi | 100 | 80 | 0.7356 | early_stopping | 2.30 | 82.7 |
| M3 m3_deeplab_r34 | 42 | dievaluasi | 100 | 83 | 0.7241 | max_epochs | 1.99 | 71.5 |
| M1 m1_unet_r34 | 43 | dievaluasi | 78 | 58 | 0.6718 | early_stopping | 1.61 | 74.3 |
| M2 m2_deeplab_r50 | 43 | dievaluasi | 100 | 81 | 0.7356 | max_epochs | 2.16 | 77.7 |
| M3 m3_deeplab_r34 | 43 | dievaluasi | 100 | 96 | 0.7202 | max_epochs | 2.00 | 72.1 |
| M1 m1_unet_r34 | 44 | dievaluasi | 100 | 95 | 0.6950 | max_epochs | 2.39 | 86.2 |
| M2 m2_deeplab_r50 | 44 | dievaluasi | 79 | 59 | 0.7296 | early_stopping | 1.99 | 90.7 |
| M3 m3_deeplab_r34 | 44 | dievaluasi | 74 | 54 | 0.7158 | early_stopping | 1.75 | 85.1 |

mIoU val hanya dipakai memilih checkpoint (epoch terbaik); bukan hasil akhir.

## 2. Hasil utama (T1)

| Model | mIoU | CI 95% mIoU | Mean Dice | Pixel acc. | Mean class acc. | mIoU tergenang |
|---|---|---|---|---|---|---|
| M1 U-Net + ResNet-34 | 0.6567 ± 0.0108 | [0.6392, 0.6751] | 0.7609 ± 0.0132 | 0.8896 ± 0.0036 | 0.7671 ± 0.0136 | 0.6384 ± 0.0144 |
| M2 DeepLabV3+ + ResNet-50 | 0.7031 ± 0.0108 | [0.6763, 0.7289] | 0.8145 ± 0.0113 | 0.9011 ± 0.0039 | 0.8338 ± 0.0097 | 0.6847 ± 0.0034 |
| M3 DeepLabV3+ + ResNet-34 | 0.6915 ± 0.0120 | [0.6662, 0.7171] | 0.8040 ± 0.0126 | 0.8947 ± 0.0031 | 0.8268 ± 0.0277 | 0.6739 ± 0.0047 |

mIoU dari confusion matrix gabungan 448 foto test per run; CI = bootstrap 2000 resampel foto (persentil). Pixel accuracy didominasi kelas berpiksel banyak, jangan dibaca sendirian.

Cara membaca: mIoU = rata-rata IoU 10 kelas; ± = sd antar 3 seed (seberapa goyah hasil bila training diulang); CI = rentang mIoU bila foto test-nya sedikit berbeda.

## 3. Uji statistik antar-model (T3)

| Perbandingan | Jenis | Δ mIoU gabungan [CI] | Median Δ per foto | Menang B / A / seri | W | p | p Holm | Signifikan | r rank-biserial |
|---|---|---|---|---|---|---|---|---|---|
| M2 − M1 | pertanyaan utama | +0.0463 [0.0278, 0.0650] | +0.0442 | 330 / 111 / 7 | 19494.0 | < 0.001 | < 0.001 | ya | +0.600 |
| M3 − M1 | efek decoder (encoder sama) | +0.0348 [0.0176, 0.0527] | +0.0342 | 313 / 129 / 6 | 24893.0 | < 0.001 | < 0.001 | ya | +0.491 |
| M2 − M3 | efek encoder (decoder sama) | +0.0115 [0.0049, 0.0182] | +0.0054 | 255 / 179 / 14 | 36505.0 | < 0.001 | < 0.001 | ya | +0.227 |

Δ = model B − model A (positif = B lebih baik). Uji dua sisi pada mIoU per foto (rerata seed per foto), n = 448 foto; α = 0.05 setelah koreksi Holm atas 3 perbandingan. r: -1..1, proporsi peringkat selisih yang memihak B dikurangi yang memihak A.

Cara membaca: 'Signifikan = ya' berarti selisih per foto kecil kemungkinannya kebetulan (p Holm < α). Signifikan belum tentu besar: lihat Δ dan r.

## 4. IoU per kelas (T2) dan kelas yang tertukar (T2b)

| ID | Kelas | M1 IoU | M2 IoU | M3 IoU | Δ M2−M1 [CI] | Δ M3−M1 [CI] | Δ M2−M3 [CI] |
|---|---|---|---|---|---|---|---|
| 0 | Background | 0.047 ± 0.045 | 0.325 ± 0.093 | 0.271 ± 0.074 | +0.278 [0.167, 0.386] | +0.224 [0.127, 0.323] | +0.054 [0.008, 0.098] |
| 1 | Building Flooded | 0.739 ± 0.001 | 0.736 ± 0.003 | 0.728 ± 0.001 | -0.003 [-0.011, 0.005] | -0.011 [-0.019, -0.002] | +0.008 [0.003, 0.012] |
| 2 | Building Non-Flooded | 0.794 ± 0.010 | 0.789 ± 0.004 | 0.792 ± 0.005 | -0.005 [-0.016, 0.004] | -0.002 [-0.009, 0.005] | -0.003 [-0.015, 0.006] |
| 3 | Road Flooded | 0.538 ± 0.028 | 0.633 ± 0.009 | 0.620 ± 0.010 | +0.095 [0.001, 0.195] | +0.082 [-0.010, 0.181] | +0.014 [-0.002, 0.032] |
| 4 | Road Non-Flooded | 0.828 ± 0.005 | 0.828 ± 0.002 | 0.823 ± 0.004 | -0.001 [-0.009, 0.005] | -0.005 [-0.012, 0.001] | +0.004 [0.000, 0.009] |
| 5 | Water | 0.679 ± 0.014 | 0.740 ± 0.005 | 0.743 ± 0.027 | +0.062 [0.011, 0.114] | +0.064 [0.023, 0.108] | -0.003 [-0.026, 0.017] |
| 6 | Tree | 0.804 ± 0.016 | 0.819 ± 0.012 | 0.808 ± 0.002 | +0.015 [-0.002, 0.032] | +0.005 [-0.012, 0.022] | +0.011 [0.003, 0.019] |
| 7 | Vehicle | 0.597 ± 0.009 | 0.620 ± 0.016 | 0.600 ± 0.010 | +0.023 [0.005, 0.044] | +0.003 [-0.014, 0.022] | +0.020 [0.009, 0.030] |
| 8 | Pool | 0.672 ± 0.015 | 0.661 ± 0.010 | 0.661 ± 0.003 | -0.012 [-0.020, -0.004] | -0.011 [-0.019, -0.004] | -0.000 [-0.010, 0.008] |
| 9 | Grass | 0.869 ± 0.008 | 0.880 ± 0.004 | 0.868 ± 0.002 | +0.010 [-0.003, 0.024] | -0.001 [-0.015, 0.013] | +0.012 [0.005, 0.019] |

Selisih per kelas dilaporkan deskriptif (PRD §9.2): CI bootstrap ditampilkan, tanpa klaim signifikansi per kelas.

| Model | Label → tebakan | Porsi | Piksel |
|---|---|---|---|
| M1 | Background → Water | 49.1% | 11,067,761 |
| M1 | Background → Grass | 36.1% | 8,135,397 |
| M1 | Road Flooded → Water | 18.9% | 4,409,837 |
| M1 | Pool → Grass | 18.0% | 352,979 |
| M1 | Water → Grass | 13.9% | 15,736,083 |
| M2 | Background → Water | 23.0% | 5,178,158 |
| M2 | Background → Grass | 15.9% | 3,582,954 |
| M2 | Pool → Grass | 15.8% | 310,788 |
| M2 | Background → Road Flooded | 9.3% | 2,093,785 |
| M2 | Road Non-Flooded → Grass | 7.9% | 5,037,571 |
| M3 | Background → Water | 23.3% | 5,238,308 |
| M3 | Background → Grass | 19.1% | 4,307,852 |
| M3 | Pool → Grass | 16.7% | 327,659 |
| M3 | Background → Road Flooded | 9.1% | 2,057,555 |
| M3 | Water → Grass | 7.9% | 8,930,690 |

## 5. Efisiensi (T4)

| Model | Parameter (juta) | GFLOPs | GMACs | Latensi CUDA (ms) | Latensi CPU (ms) | Waktu latih/run (jam) | Detik/epoch |
|---|---|---|---|---|---|---|---|
| M1 U-Net + ResNet-34 | 24.44 | 189.6 | 94.8 | 23.1 [22.9–23.3] | 558.9 [551.8–567.4] | 2.08 ± 0.41 | 80.2 |
| M2 DeepLabV3+ + ResNet-50 | 26.68 | 219.6 | 109.8 | 25.3 [25.1–25.5] | 887.0 [872.2–905.6] | 2.15 ± 0.15 | 83.7 |
| M3 DeepLabV3+ + ResNet-34 | 22.44 | 189.4 | 94.7 | 15.7 [15.6–16.0] | 535.1 [529.1–539.6] | 1.91 ± 0.14 | 76.3 |

Latensi = median [kuartil 25–75%] waktu satu prediksi, batch 1, setelah pemanasan. GFLOPs: 1 MAC = 2 FLOP. Waktu latih = rerata ± sd antar-seed (mencakup validasi tiap epoch).

## 6. Kasus gagal (T5)

| Model | Foto | mIoU foto | Kelas dominan (porsi) | Tertukar terbesar (porsi foto) | Dugaan penyebab |
|---|---|---|---|---|---|
| M1 | 7743 | 0.117 | Water (100%) | Water → Grass (30%) | Galat label: seluruh foto dilabel Water padahal ±seperempat kiri adalah halaman rumput (dengan tenda dan pagar) dan tepi kanan rumput; pantulan matahari (silau) di permukaan air ditebak Background oleh ketiga model. |
| M1 | 7450 | 0.177 | Background (81%) | Background → Road Flooded (42%) | Kebisingan label: badan air banjir yang luas dilabel Background (sudah tercatat di F2, PRD §20 v1.2); model menebak Water / Road Flooded, yang secara visual masuk akal. |
| M1 | 8784 | 0.183 | Grass (87%) | Background → Water (13%) | Kebisingan label serupa 7450: kolam/genangan di kiri dilabel Background; model menebak Water. |
| M1 | 6594 | 0.189 | Grass (96%) | Road Non-Flooded → Grass (3%) | Foto hampir seluruhnya Grass: jalan beton tipis dan pohon kecil terlewat; tribun dan atap dugout di bawah dilabel Grass/Road sehingga tebakan Building/Vehicle model di situ dihitung salah. Dengan sedikit kelas per foto, tiap kesalahan kecil menurunkan mIoU foto sangat besar. |
| M1 | 8511 | 0.201 | Grass (89%) | Tree → Water (4%) | Tanggul dengan tanah gelap/berlumpur di antara vegetasi rendah: DeepLabV3+ menebak sebagian besar sebagai Water; label bagian itu Grass, sementara genangan banjir sungguhan di pojok kiri atas justru dilabel Tree. Pada U-Net, tebakan kecil Water/Road Flooded di tepi atas ikut menurunkan mIoU foto. |
| M2 | 7743 | 0.042 | Water (100%) | Water → Background (63%) | Galat label: seluruh foto dilabel Water padahal ±seperempat kiri adalah halaman rumput (dengan tenda dan pagar) dan tepi kanan rumput; pantulan matahari (silau) di permukaan air ditebak Background oleh ketiga model. |
| M2 | 7927 | 0.131 | Grass (100%) | Grass → Tree (61%) | Sama dengan 7926 (frame berurutan): semak belukar rapat dilabel Grass, ditebak Tree. |
| M2 | 8511 | 0.136 | Grass (89%) | Grass → Water (70%) | Tanggul dengan tanah gelap/berlumpur di antara vegetasi rendah: DeepLabV3+ menebak sebagian besar sebagai Water; label bagian itu Grass, sementara genangan banjir sungguhan di pojok kiri atas justru dilabel Tree. Pada U-Net, tebakan kecil Water/Road Flooded di tepi atas ikut menurunkan mIoU foto. |
| M2 | 7926 | 0.164 | Grass (100%) | Grass → Tree (66%) | Semak belukar rapat (bukan rumput pendek) dilabel Grass, ketiga model menebak Tree; FloodNet tidak punya kelas semak sehingga batas Tree vs Grass ambigu (frame berurutan dengan 7927). |
| M2 | 6594 | 0.227 | Grass (96%) | Road Non-Flooded → Grass (3%) | Foto hampir seluruhnya Grass: jalan beton tipis dan pohon kecil terlewat; tribun dan atap dugout di bawah dilabel Grass/Road sehingga tebakan Building/Vehicle model di situ dihitung salah. Dengan sedikit kelas per foto, tiap kesalahan kecil menurunkan mIoU foto sangat besar. |
| M3 | 7743 | 0.035 | Water (100%) | Water → Background (68%) | Galat label: seluruh foto dilabel Water padahal ±seperempat kiri adalah halaman rumput (dengan tenda dan pagar) dan tepi kanan rumput; pantulan matahari (silau) di permukaan air ditebak Background oleh ketiga model. |
| M3 | 7926 | 0.112 | Grass (100%) | Grass → Tree (66%) | Semak belukar rapat (bukan rumput pendek) dilabel Grass, ketiga model menebak Tree; FloodNet tidak punya kelas semak sehingga batas Tree vs Grass ambigu (frame berurutan dengan 7927). |
| M3 | 7927 | 0.136 | Grass (100%) | Grass → Tree (59%) | Sama dengan 7926 (frame berurutan): semak belukar rapat dilabel Grass, ditebak Tree. |
| M3 | 10829 | 0.201 | Grass (88%) | Water → Road Non-Flooded (8%) | Air banjir keruh kecokelatan (memantulkan awan) di sudut kiri atas ditebak Road Non-Flooded oleh DeepLabV3+-R34 (warna dan tekstur mirip jalan tanah). |
| M3 | 8511 | 0.208 | Grass (89%) | Grass → Water (39%) | Tanggul dengan tanah gelap/berlumpur di antara vegetasi rendah: DeepLabV3+ menebak sebagian besar sebagai Water; label bagian itu Grass, sementara genangan banjir sungguhan di pojok kiri atas justru dilabel Tree. Pada U-Net, tebakan kecil Water/Road Flooded di tepi atas ikut menurunkan mIoU foto. |

mIoU foto = rerata 3 seed; kelas yang ditebak tetapi tidak ada di label ikut dihitung (IoU 0), sehingga foto yang hanya berisi sedikit kelas mudah bernilai rendah. Dugaan penyebab = tafsiran dari melihat G8, dibaca dari `catatan_kasus_gagal.yaml` (bukan hasil hitungan).

## 7. Jawaban hipotesis (aturan ditetapkan sebelum test, lihat docstring `reporting/summary.py`)

| Hipotesis | Status | Rincian |
|---|---|---|
| H1 | **didukung** | M2 − M1: Δ mIoU gabungan +0.0463 [0.0278, 0.0650]; Wilcoxon per foto p Holm = < 0.001, r = +0.600. |
| H2 | **didukung** | |Δ decoder (M3−M1)| − |Δ total (M2−M1)| = -0.0115 [-0.0182, -0.0049] (bootstrap, deskriptif). Uraian: Δ total +0.0463 = decoder +0.0348 + encoder +0.0115 (M2−M3). |
| H3 | **sebagian** | Selisih IoU (deskriptif): Vehicle M1−M2 -0.023 [-0.044, -0.005]; Vehicle M1−M3 -0.003 [-0.022, 0.014]; Pool M1−M2 +0.012 [0.004, 0.020]; Pool M1−M3 +0.011 [0.004, 0.019]. |
| H4 | **sebagian** | Kelas yang diduga sulit: Building Flooded, Road Flooded, Vehicle, Pool; 3 dari 4 masuk 4 kelas ber-IoU terendah (rerata semua model). Urutan IoU dari terendah: Background 0.214, Road Flooded 0.597, Vehicle 0.606, Pool 0.665, Water 0.721, Building Flooded 0.734, Building Non-Flooded 0.792, Tree 0.810, Road Non-Flooded 0.826, Grass 0.872. Kebocoran kelompok (porsi piksel): M1: tergenang→tidak 2.4%, tidak→tergenang 2.6%; M2: tergenang→tidak 1.8%, tidak→tergenang 2.6%; M3: tergenang→tidak 2.0%, tidak→tergenang 2.7%. |
| H5 | **didukung** | M2 dibanding M1: parameter 1.09×, GFLOPs 1.16×, latensi akselerator 1.10×, latensi CPU 1.59×. |

H2–H4 deskriptif; hanya H1 (dan T3) yang memakai uji signifikansi.

## 8. Data (T6)

| Kelas | % piksel train | % piksel val | % piksel test |
|---|---|---|---|
| **Jumlah foto** | 1445 | 450 | 448 |
| Background | 1.74% | 2.28% | 2.14% |
| Building Flooded | 1.79% | 1.99% | 1.87% |
| Building Non-Flooded | 3.22% | 2.83% | 3.39% |
| Road Flooded | 3.14% | 2.84% | 2.53% |
| Road Non-Flooded | 5.43% | 5.79% | 5.90% |
| Water | 11.12% | 11.29% | 10.91% |
| Tree | 17.46% | 18.66% | 17.84% |
| Vehicle | 0.18% | 0.18% | 0.17% |
| Pool | 0.21% | 0.19% | 0.19% |
| Grass | 55.71% | 53.94% | 55.05% |

## 8b. Literatur FloodNet (T7)

| Rujukan | Model | Kelas | Split | Input | Dievaluasi di | mIoU (%) | Sumber angka | Catatan |
|---|---|---|---|---|---|---|---|---|
| rahnemoonfar | ENet | 9 | 70% latih / 30% val+test (pembagian paper) | resize 713×713 | test | 42.61 | Tabel 4 (arXiv 2012.02951v1) | 9 kelas tanpa Background; epoch & loss tidak disebut; versi IEEE Access tidak terbaca |
| rahnemoonfar | DeepLabV3+ | 9 | 70% latih / 30% val+test (pembagian paper) | resize 713×713 | test | 61.53 | Tabel 4 (arXiv 2012.02951v1) | backbone tidak disebut; LR awal 0,01 poly |
| rahnemoonfar | PSPNet (ResNet-101) | 9 | 70% latih / 30% val+test (pembagian paper) | resize 713×713 | test | 79.69 | Tabel 4 (arXiv 2012.02951v1) | terbaik di semua kelas menurut paper; kendaraan & kolam paling sulit |
| khan | U-Net | 9 | 70/30 (strategi paper FloodNet) | crop 512×512 | val | 50.84 | Tabel 3 + bagian Experiment Results, teks lengkap MDPI (dicek 16 Des 2026); 70% latih, 30% validasi, tanpa set uji terpisah | baseline pralatih di-fine-tune; 200 sampel per kelas + augmentasi |
| khan | DeepLabv3+ | 9 | 70/30 (strategi paper FloodNet) | crop 512×512 | val | 58.61 | Tabel 3 + bagian Experiment Results, teks lengkap MDPI (dicek 16 Des 2026); 70% latih, 30% validasi, tanpa set uji terpisah | idem |
| khan | PSPNet | 9 | 70/30 (strategi paper FloodNet) | crop 512×512 | val | 80.35 | Tabel 3 + bagian Experiment Results, teks lengkap MDPI (dicek 16 Des 2026); 70% latih, 30% validasi, tanpa set uji terpisah | idem |
| khan | Res-inception U-shape (usulan) | 9 | 70/30 (strategi paper FloodNet) | crop 512×512 | val | 84.72 | Tabel 3 + bagian Experiment Results, teks lengkap MDPI (dicek 16 Des 2026); 70% latih, 30% validasi, tanpa set uji terpisah | 100 epoch, SGD, loss CE + Dice |
| icrai2023 | SegFormer | tidak disebut | tidak disebut | tidak disebut | tidak disebut | 82.22 | abstrak | juga membandingkan UNet, SegNet, PSPNet, DeepLabv3+ (angka di teks lengkap, belum terbaca) |
| shaheen | SwinSegFormer | tidak disebut | tidak disebut | tidak disebut | val | 75.10 | abstrak | teks lengkap IEEE tidak terbaca |
| preetha | Swin Transformer + decoder ringan | 10 | tidak disebut | 224×224 | val | 84.10 | teks lengkap (Scientific Reports, dicek 31 Des 2026) | dengan DenseCRF dan TTA; praproses CLAHE + filter bilateral |
| floodlens2026 | UNet++ (EfficientNet-B4), semi-supervised | 10 | tidak disebut | tidak disebut | val | 77.00 | abstrak | memakai >1000 foto tak berlabel (pseudo-label); abstrak memberi 0,77 |
| ic2sda2025 | U-Net (ResNet-50) | 10 | resmi 1445/450/448 (teks juga menyebut hanya 398 foto latih berlabel; tidak konsisten) | 256×256 | val | 37.70 | Tabel III (PDF) | satu run, CE, AdamW, batch 32, ±60 epoch; teks grafik menyebut val mIoU U-Net berosilasi 0,50–0,54, tidak cocok dengan tabel |
| ic2sda2025 | DeepLabV3+ (ResNet-50) | 10 | resmi 1445/450/448 (teks juga menyebut hanya 398 foto latih berlabel; tidak konsisten) | 256×256 | val | 67.80 | Tabel III (PDF) | satu run; tanpa angka test, seed ganda, atau uji statistik; recall Vehicle 37,6% (U-Net 3%) |
| aydin2026 | U-Net (ResNet-34) | 10 | acak 70/15/15 (bukan resmi) | resize 512×512 | tidak disebut | 54.99 | Tabel 2 (PDF), rerata IoU per kelas dihitung ulang dan cocok | batch 2, Adam lr 1e-4, CE; himpunan evaluasi tabel tidak disebut tegas; U-Net IoU 0 pada Vehicle dan Pool |
| aydin2026 | DeepLabV3+ (ResNet-34) | 10 | acak 70/15/15 (bukan resmi) | resize 512×512 | tidak disebut | 68.87 | Tabel 2 (PDF), rerata IoU per kelas dihitung ulang dan cocok | batch 2, Adam lr 1e-4, CE; himpunan evaluasi tabel tidak disebut tegas; U-Net IoU 0 pada Vehicle dan Pool |
| aydin2026 | DeepLabV3+ (ResNet-50) | 10 | acak 70/15/15 (bukan resmi) | resize 512×512 | tidak disebut | 64.46 | Tabel 2 (PDF), rerata IoU per kelas dihitung ulang dan cocok | batch 2, Adam lr 1e-4, CE; himpunan evaluasi tabel tidak disebut tegas; U-Net IoU 0 pada Vehicle dan Pool |
| penelitian ini | U-Net + ResNet-34 | 10 | resmi (1445 / 450 / 448) | crop 512 dari 1024×768; uji 1024×768 | test | 65.67 ± 1.08 | T1/T2 | rerata ± sd 3 seed |
| penelitian ini | U-Net + ResNet-34 | 9 | resmi (1445 / 450 / 448) | crop 512 dari 1024×768; uji 1024×768 | test | 72.45 ± 0.75 | T1/T2 | tanpa Background, eksploratif (post-hoc) |
| penelitian ini | DeepLabV3+ + ResNet-50 | 10 | resmi (1445 / 450 / 448) | crop 512 dari 1024×768; uji 1024×768 | test | 70.31 ± 1.08 | T1/T2 | rerata ± sd 3 seed |
| penelitian ini | DeepLabV3+ + ResNet-50 | 9 | resmi (1445 / 450 / 448) | crop 512 dari 1024×768; uji 1024×768 | test | 74.50 ± 0.49 | T1/T2 | tanpa Background, eksploratif (post-hoc) |
| penelitian ini | DeepLabV3+ + ResNet-34 | 10 | resmi (1445 / 450 / 448) | crop 512 dari 1024×768; uji 1024×768 | test | 69.15 ± 1.20 | T1/T2 | rerata ± sd 3 seed |
| penelitian ini | DeepLabV3+ + ResNet-34 | 9 | resmi (1445 / 450 / 448) | crop 512 dari 1024×768; uji 1024×768 | test | 73.83 ± 0.52 | T1/T2 | tanpa Background, eksploratif (post-hoc) |

Angka literatur dicatat dari paper (F7, lihat docs/KAJIAN_PUSTAKA.md) dan TIDAK sebanding langsung: jumlah kelas, split, resolusi, dan set evaluasi (val vs test) berbeda. Angka 'abstrak' = hanya abstrak yang terbaca.

## 9. Grafik

- G2: [`figures/G2_distribusi_kelas.png`](figures/G2_distribusi_kelas.png)
- G3: [`figures/G3_iou_per_kelas.png`](figures/G3_iou_per_kelas.png)
- G4: [`figures/G4_confusion.png`](figures/G4_confusion.png)
- G5: [`figures/G5_kurva_latih.png`](figures/G5_kurva_latih.png)
- G6: [`figures/G6_contoh_prediksi.png`](figures/G6_contoh_prediksi.png)
- G7: [`figures/G7_akurasi_latensi.png`](figures/G7_akurasi_latensi.png)
- G8 M1: [`figures/G8_kasus_gagal_M1.png`](figures/G8_kasus_gagal_M1.png)
- G8 M2: [`figures/G8_kasus_gagal_M2.png`](figures/G8_kasus_gagal_M2.png)
- G8 M3: [`figures/G8_kasus_gagal_M3.png`](figures/G8_kasus_gagal_M3.png)

G1 (diagram arsitektur) dibuat bersama naskah (F8); T7 (pembanding literatur) di F7.

