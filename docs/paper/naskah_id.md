---
title: "U-Net versus DeepLabV3+ untuk Segmentasi Semantik Multikelas Citra UAV Pascabanjir pada FloodNet"
running_title: "U-Net versus DeepLabV3+ pada FloodNet"
authors: "[Nama Penulis Pertama]^1^, [Nama Penulis Kedua]^1,*^"
affiliations:
  - "¹ [Nama Departemen, Nama Universitas, Kota, Kode Pos, Negara]"
contact: "E-mail: [penulis.pertama@universitas.ac.id]  |  *[penulis.korespondensi@universitas.ac.id]"
dateline: "Received: DD Month YYYY | Revised: DD Month YYYY | Accepted: DD Month YYYY | Published: DD Month YYYY"
keywords: [DeepLabV3+, FloodNet, pembelajaran mendalam, pemetaan banjir, segmentasi semantik, U-Net, wahana udara nirawak]
abstract: >-
  Citra wahana udara nirawak (UAV) yang diambil setelah banjir membantu penilaian kerusakan secara cepat, tetapi studi
  yang membandingkan arsitektur segmentasi pada data ini umumnya hanya memakai satu kali pelatihan dan protokol yang
  tidak setara, sehingga selisih yang dilaporkan bisa sebagian merupakan kebetulan. Penelitian ini membandingkan U-Net
  dengan encoder ResNet-34 dan DeepLabV3+ dengan encoder ResNet-50 untuk segmentasi semantik
  {{C.classes.num_classes|int}} kelas pada FloodNet, serta memisahkan efek decoder dari efek encoder melalui model
  kontrol DeepLabV3+ ResNet-34. Semua model dilatih dengan satu protokol (loss cross-entropy ditambah Dice, AdamW,
  pembagian resmi
  {{T6.n_images.pixel_fraction_train|int}}/{{T6.n_images.pixel_fraction_val|int}}/{{T6.n_images.pixel_fraction_test|int}},
  tiga seed per model); checkpoint dipilih hanya dari data validasi dan data uji dipakai satu kali. Selisih diuji per
  citra dengan uji peringkat bertanda Wilcoxon, koreksi Holm, dan selang kepercayaan bootstrap berpasangan.
  DeepLabV3+ ResNet-50 mencapai mIoU uji {{T1.M2.miou_mean|pct2}}% dibanding {{T1.M1.miou_mean|pct2}}% untuk U-Net
  ({{T3.M2-M1.miou_diff|spct2}} poin, CI 95% {{T3.M2-M1.ci_low|pct2}} hingga {{T3.M2-M1.ci_high|pct2}}; lebih baik pada
  {{T3.M2-M1.wins_b|int}} dari {{T6.n_images.pixel_fraction_test|int}} citra; p Holm {{T3.M2-M1.p_holm|p}}). Decoder
  menyumbang sekitar {{X.decoder_share|pct0}}% dari selisih ini dan encoder {{X.encoder_share|pct0}}%. Tanpa kelas
  Background yang labelnya bising, selisih turun menjadi {{X.diff9.M2-M1|pct2}} poin, dan kendaraan serta kolam tetap
  sulit bagi semua model. DeepLabV3+ ResNet-50 {{X.ratio_M2_M1.accel_ms_median|x2}} lebih lambat daripada U-Net di GPU,
  sedangkan kontrol ResNet-34 paling cepat. Dalam protokol terkendali, pilihan decoder lebih menentukan daripada
  kedalaman encoder.
---

# 1. PENDAHULUAN

Banjir termasuk bencana alam yang paling sering terjadi dan paling merusak, dan dampaknya paling berat di wilayah
dengan infrastruktur pemantauan yang minim [@nearing]. Pembelajaran mendalam berbasis satelit kini mampu memetakan
luas banjir dalam skala global [@misra], dan kecerdasan buatan makin banyak dipasang dalam sistem peringatan dini dan
risiko multi-bahaya [@reichstein]. Namun, pengamatan satelit sering terhalang awan saat kejadian berlangsung, dan
resolusi spasialnya terlalu kasar untuk membedakan jalan tergenang dari jalan yang utuh [@tao; @zhangm]. Karena itu,
alternatif pembelajaran mesin bagi model hidrodinamika yang mahal komputasinya mulai banyak dikaji untuk pemetaan
genangan [@silwal].

Wahana udara nirawak (UAV) menutup celah ini dengan citra beresolusi sentimeter yang diambil tidak lama setelah
bencana [@munawar]. Jaringan saraf konvolusional (CNN) untuk segmentasi semantik merupakan cara paling praktis untuk
mengubah citra tersebut menjadi peta air, bangunan rusak, dan jalan terputus [@adikari], dan kondisi lapangan menuntut
model yang dapat berjalan dekat sensor karena infrastruktur cloud sering tidak tersedia [@hernandez]. FloodNet, dataset
UAV pasca-Badai Harvey dengan label tingkat piksel untuk bangunan dan jalan tergenang maupun tidak, air, kendaraan,
kolam, pohon, dan rumput, telah menjadi tolok ukur rujukan untuk tugas ini [@rahnemoonfar], dilengkapi dataset lain
seperti RescueNet [@rescuenet].

U-Net [@ronneberger] dan DeepLabV3+ [@chen2018] adalah dua baseline yang paling sering dipakai pada FloodNet dan pada
citra banjir secara umum, tetapi hasil perbandingan yang dipublikasikan sangat berbeda. Pada FloodNet saja, selisih
keduanya yang dilaporkan berkisar dari beberapa poin hingga sekitar tiga puluh poin mean intersection over union
(mIoU), dengan ukuran input, pembagian data, jumlah kelas, dan himpunan evaluasi yang berbeda-beda. Sebagian besar
perbandingan juga mengubah dua hal sekaligus, yaitu decoder dan encoder, sehingga tidak jelas komponen mana yang
menyebabkan selisih. Selain itu, hampir semuanya hanya melaporkan satu kali pelatihan per model, padahal efek acak
selama pelatihan saja dapat mengubah urutan model segmentasi [@akesson].

Penelitian yang paling dekat memperlihatkan kedua masalah tersebut. Sebuah studi konferensi membandingkan U-Net dan
DeepLabV3+ pada FloodNet dengan encoder ResNet-50 yang sama, tetapi hanya melaporkan satu kali pelatihan dan skor
validasi [@ic2sda2025]. Perbandingan terkendali terbaru dengan encoder yang sama, tiga seed, dan uji Wilcoxon tidak
menemukan perbedaan signifikan antara U-Net dan DeepLabV3+ pada tile UAV pertanian [@controlled2026]. Hal ini
memunculkan pertanyaan apakah selisih besar yang dilaporkan pada FloodNet tetap bertahan di bawah protokol terkendali
pada citra pascabanjir. Penelitian ini menjawab pertanyaan tersebut dengan perbandingan yang dirancang sebelum
pelatihan pada pembagian resmi FloodNet: semua model memakai alur data, loss, optimizer, jadwal laju belajar, dan aturan
checkpoint yang sama, dan data uji dipakai satu kali. Lima hipotesis ditetapkan sebelum pelatihan dan dijawab di
Bagian 4:

- **H1.** DeepLabV3+ dengan ResNet-50 mencapai mIoU setidaknya setara U-Net dengan ResNet-34, berkat konteks
  multi-skala ASPP dan encoder yang lebih besar (M2 dibanding M1).
- **H2.** Dengan encoder ResNet-34 yang sama, selisih akibat decoder (M3 dibanding M1) lebih kecil daripada selisih
  penuh antara M2 dan M1.
- **H3.** U-Net lebih baik pada objek kecil atau tipis, yaitu kendaraan dan kolam, berkat skip connection
  multi-skala; tepi jalan, yang juga disebut saat hipotesis ditulis, tidak memiliki metrik khusus sehingga tidak dinilai.
- **H4.** Kelas tersulit adalah kendaraan, kolam, dan kelas tergenang yang harus dibedakan dari pasangan tidak
  tergenangnya (Building Flooded dan Road Flooded).
- **H5.** DeepLabV3+ dengan ResNet-50 lebih berat dan lebih lambat daripada U-Net dengan ResNet-34.

Pengujian hipotesis tersebut dengan protokol terkendali menghasilkan kontribusi berikut.

- Perbandingan terkendali dengan banyak seed antara U-Net dengan ResNet-34 dan DeepLabV3+ dengan ResNet-50 untuk
  segmentasi {{C.classes.num_classes|int}} kelas pada data uji resmi FloodNet, dengan uji Wilcoxon berpasangan per
  citra, koreksi Holm, dan selang kepercayaan bootstrap berpasangan.
- Penguraian selisih keseluruhan menjadi efek decoder dan efek encoder melalui model kontrol DeepLabV3+ ResNet-34 yang
  berbagi encoder dengan U-Net dan berbagi decoder dengan DeepLabV3+ ResNet-50.
- Analisis per kelas dan analisis galat yang memisahkan perbedaan model yang sesungguhnya dari pengaruh label yang
  bising, disertai perbandingan akurasi dan efisiensi (parameter, GFLOPs, serta latensi GPU dan CPU).

Bagian selanjutnya disusun sebagai berikut. Bagian 2 mengulas penelitian terkait dan merumuskan celah penelitian.
Bagian 3 menguraikan kerangka kerja, loss dan metrik, dataset, analisis statistik, dan pengaturan eksperimen. Bagian 4
menyajikan dan membahas hasil, dan Bagian 5 berisi kesimpulan.

# 2. PENELITIAN TERKAIT

## 2.1 Segmentasi Banjir dari Citra UAV dan FloodNet

FloodNet menyediakan citra UAV beresolusi tinggi yang diambil setelah Badai Harvey dengan anotasi tingkat piksel, dan
baseline aslinya melaporkan mIoU uji 42,61%, 61,53%, dan 79,69% untuk ENet, DeepLabV3+, dan PSPNet pada sembilan kelas
[@rahnemoonfar]. Sejak itu muncul dataset UAV pascabencana lain, antara lain RescueNet [@rescuenet]; AIFloodSense, yang
mencakup kejadian banjir di banyak negara dan menunjukkan bahwa generalisasi lintas domain masih terbatas
[@aifloodsense2026]; DeepFlood, yang menggabungkan data udara dan SAR serta menyoroti vegetasi tergenang sebagai salah
satu kategori tersulit [@fawakherji]; BlessemFlood21 untuk air banjir sungai [@polushko]; dan citra udara pasca-Badai
Helene untuk estimasi puing [@debris2025]. FloodNet juga dipakai untuk klasifikasi citra banjir di tingkat citra
[@floodclass2023] dan untuk prediksi kerusakan bangunan multikelas dengan transformer semi-supervised
[@semisupdamage2023].

Untuk segmentasi semantik pada FloodNet, model berbentuk U multi-skala dibandingkan dengan U-Net, DeepLabV3+, dan
PSPNet pada sembilan kelas dengan pembagian data sendiri [@khan], dan SegFormer mengungguli UNet, SegNet, PSPNet, serta
DeepLabV3+ pada FloodNet dan RescueNet [@icrai2023]. Model berbasis transformer melaporkan mIoU validasi 75,1%
(SwinSegFormer) [@shaheen] dan 84,1% (Swin Transformer dengan DenseCRF dan augmentasi saat uji pada 224 × 224 piksel)
[@preetha], sedangkan UNet++ semi-supervised mencapai sekitar 77% mIoU validasi pada tugas sepuluh kelas
[@floodlens2026]. Optimasi hiperparameter U-Net secara metaheuristik masih menyisakan objek kecil yang terlewat dan
kekeliruan antara kelas tergenang dan tidak tergenang [@ingarss2025], dan perbandingan U-Net dengan DeepLabV3+ yang
sama-sama memakai encoder ResNet-50 melaporkan mIoU validasi 37,7% dan 67,8% dari satu kali pelatihan [@ic2sda2025].
Studi banjir UAV lain membahas segmentasi tanpa supervisi berbasis warna [@simantiris], segmentasi interaktif berbasis
prompt saat anotasi langka [@shi], segmentasi objek terdampak seperti jalan dan bangunan tergenang [@sui], atensi
transformer multi-skala untuk latar yang ramai [@charandabi], dan segmentasi banjir biner dengan attention U-Net
[@aini]. Jaringan fusi SAR–DEM yang juga bernama FloodNet [@lgrsfloodnet2025] tidak berkaitan dengan dataset yang
dipakai di sini.

## 2.2 Keluarga U-Net dan DeepLab pada Data Banjir dan Air

U-Net adalah jaringan encoder–decoder yang skip connection-nya meneruskan fitur beresolusi tinggi ke decoder
[@ronneberger], dan rancangannya yang modular menjadikannya arsitektur segmentasi yang paling luas dipakai
[@azad2024]. DeepLab memperkenalkan konvolusi atrous dan atrous spatial pyramid pooling (ASPP) untuk menangkap konteks
multi-skala [@chen2017deeplab], dan DeepLabV3+ menambahkan decoder ringan dengan konvolusi separable [@chen2018]. Pada
citra udara, DeepLabV3+ diuntungkan oleh ASPP tetapi kehilangan detail saat upsampling [@lgrsdlv3], sehingga muncul
varian berbasis atensi [@wangyan]. Kedua keluarga biasanya memakai encoder residual [@he2016], dan ensemble U-Net dengan
backbone berbeda telah diterapkan pada data penginderaan jauh termasuk citra UAV [@unetensemble2024]. Citra UAV
memuat objek dengan skala yang sangat beragam sehingga penggabungan fitur tingkat rendah dan tinggi secara langsung
menurunkan presisi [@uavseg2025]; ketimpangan kelas, objek kecil, dan batas yang rumit memperberat tugas
[@mambauav2024]; dan downsampling atau pemotongan citra resolusi tinggi mengorbankan detail atau konteks global
[@ovssuav2025]. Rancangan real-time seperti UNet-ResNet18 dengan atensi global–lokal ditujukan untuk penerapan pada
platform UAV [@glia2025]. Survei dan perbandingan yang lebih luas mencakup segmentasi penginderaan jauh [@huang],
pembelajaran dari sedikit sampel berlabel [@yua], transformer versus CNN untuk tutupan lahan [@chenm], serta CNN
versus vision transformer untuk pemetaan tanaman [@ricecomp2023].

Perbandingan langsung pada data banjir dan air tidak sepakat soal pemenang. UNet dengan encoder EfficientNet
mengungguli SegNet dan DeepLabV3+ untuk segmentasi banjir [@karci], DeepLabV3 dengan ResNet-50 dibandingkan dengan
backbone lain untuk area banjir [@chandio], dan ResNet-50 menjadi backbone DeepLabV3+ terbaik untuk delineasi banjir
dari citra UAS [@nhres2025]. Dengan encoder ResNet-34 yang sama dan protokol identik, DeepLabV3+ menjadi yang terbaik
dari empat arsitektur untuk segmentasi badan air [@mahmoudnia]. Segmentasi air sungai dipersulit oleh pantulan langit
dan warna air yang beragam [@moghimi]; SAM yang di-fine-tune mengungguli U-Net pada pemetaan banjir dari citra udara
[@shokati]; dan model fondasi geospasial hanya berbeda beberapa persen dari U-Net dan DeepLabV3+ dalam pemetaan genangan
[@kaushik]. U-Net, PSPNet, DeepLabV3, dan Mask R-CNN juga telah dibandingkan pada data SAR Sentinel-1 [@andrew; @toma].
Rancangan yang paling dekat dengan penelitian ini adalah perbandingan terkendali U-Net, DeepLabV3, dan DeepLabV3+
dengan encoder ResNet-34 yang sama, pembagian data tetap, tiga seed, dan uji Wilcoxon pada tile UAV pertanian; studi
itu tidak menemukan perbedaan signifikan antar-arsitektur dengan loss cross-entropy dan melaporkan U-Net sebagai yang
paling tidak stabil antar-seed [@controlled2026].

## 2.3 Ketimpangan Kelas dan Praktik Evaluasi

Loss segmentasi umumnya berbasis cross-entropy, Dice, atau gabungan keduanya, dan ketahanannya terhadap ketimpangan
kelas berbeda-beda [@yeung2022]. Loss Dice diperkenalkan untuk mengatasi ketimpangan antara objek dan latar
[@milletari], dan survei terbaru memasangkan loss dengan metrik serta rancangan multi-loss untuk data timpang
[@terven2025]. Dalam penginderaan jauh, ketimpangan kelas dan anotasi yang tidak lengkap, ketika objek tak berlabel
menjadi contoh negatif, merusak pelatihan [@imbalancers2026], dan anotasi tingkat piksel pasti mengandung derau,
terutama di batas antarkelas [@noisyann2025]. Untuk evaluasi, rekomendasi konsensus mengutamakan IoU dan Dice untuk
segmentasi semantik dan menganjurkan selang kepercayaan pada metrik [@maierhein2024], studi Delphi mengatalogkan jebakan
dalam pemilihan metrik [@reinke2024], dan panduan lain menjelaskan cara memilih uji statistik saat membandingkan model
[@rainio]. Keacakan pelatihan saja, yang dikaji pada 50 seed nnU-Net, membuat perbandingan dengan satu kali pelatihan
tidak andal [@akesson], dan tolok ukur model segmentasi ringan mulai melaporkan beberapa seed bersama latensi
[@edgebench2026].

## 2.4 Celah Penelitian

Ada tiga celah dari ulasan ini. Pertama, perbandingan U-Net dan DeepLabV3+ pada FloodNet memakai pembagian data,
himpunan kelas, ukuran input, dan himpunan evaluasi yang berbeda, dan tidak ada yang melaporkan banyak seed atau uji
statistik berpasangan pada data uji resmi. Kedua, perbandingan tersebut mengubah decoder dan encoder sekaligus sehingga
sumber selisih tidak diketahui. Ketiga, akurasi jarang dilaporkan bersama biaya model, padahal penerapan dekat sensor
merupakan tujuan yang dinyatakan. Sejauh penelusuran kami, ini adalah studi FloodNet pertama yang menggabungkan
perbandingan berpasangan banyak seed pada data uji resmi, penguraian efek decoder dan encoder, dan analisis efisiensi.

# 3. METODOLOGI

## 3.1 Gambaran Kerangka Kerja

Gambar {fig:pipeline} merangkum kerangka kerja penelitian. Citra dan mask dari pembagian resmi FloodNet diubah
ukurannya satu kali lalu disimpan sebagai cache, citra latih diaugmentasi saat pelatihan, dan setiap model dilatih tiga
kali dengan seed berbeda. Checkpoint dengan mIoU validasi tertinggi disimpan, dan hanya checkpoint ini yang dievaluasi
satu kali pada citra uji penuh. Bagian bawah Gambar {fig:pipeline} memperlihatkan desain perbandingan. M1 (U-Net dengan
ResNet-34) dan M2 (DeepLabV3+ dengan ResNet-50) adalah dua model utama. M3 (DeepLabV3+ dengan ResNet-34) adalah model
kontrol yang berbagi encoder dengan M1 dan berbagi decoder dengan M2, sehingga M3 − M1 mengisolasi efek decoder dan
M2 − M3 mengisolasi efek encoder, dan jumlah keduanya sama dengan selisih utama M2 − M1.

@fig pipeline G1 full: Gambaran penelitian. (a) Alur data, pelatihan, dan evaluasi; semua nilai dibaca dari berkas
konfigurasi. (b) Desain perbandingan terkendali: kontrol M3 berbagi encoder dengan M1 dan decoder dengan M2.

Ketiga model dibangun dengan pustaka segmentation-models-pytorch [@smp] di atas PyTorch [@paszke], dengan encoder yang
diinisialisasi dari bobot ImageNet [@deng2009]. Decoder U-Net memiliki lima tahap upsampling dengan lebar kanal
{{C.models.m1_unet_r34.arch_params.decoder_channels|list}} dan skip connection di setiap skala. Kedua model DeepLabV3+
memakai output stride {{C.models.m2_deeplab_r50.arch_params.encoder_output_stride|int}}, ASPP separable dengan
{{C.models.m2_deeplab_r50.arch_params.decoder_channels|int}} kanal dan laju dilatasi
{{C.models.m2_deeplab_r50.arch_params.decoder_atrous_rates|list}}, yaitu nilai bawaan pustaka, bukan laju 6, 12, dan 18
yang dipakai DeepLabV3 asli untuk output stride ini [@chen2017deeplab], satu skip fitur tingkat rendah pada stride 4,
dan upsampling akhir ×{{C.models.m2_deeplab_r50.arch_params.upsampling|int}}. M2 dan M3 hanya berbeda pada encoder.

## 3.2 Formulasi Loss dan Metrik

Semua model meminimalkan jumlah suku cross-entropy per piksel dan suku soft Dice, seperti pada {eq:loss}, dengan
λ_{CE} = {{C.base.train.loss.ce_weight|f0}} dan λ_{Dice} = {{C.base.train.loss.dice_weight|f0}} serta tanpa bobot kelas.

@eq loss: L = λ_{CE} L_{CE} + λ_{Dice} L_{Dice}

Suku cross-entropy pada {eq:ce} dirata-rata atas N piksel sah dalam satu batch, dengan p_{i,c} adalah peluang softmax
kelas c pada piksel i dan yᵢ adalah kelas sebenarnya dari piksel i; piksel di luar citra akibat augmentasi diabaikan.

@eq ce: L_{CE} = −(1/N) Σ_{i} log p_{i,yᵢ}

Suku Dice pada {eq:dice} dihitung per kelas atas seluruh batch dan dirata-rata atas himpunan Cₚ berisi kelas yang
muncul di batch tersebut, dengan g_{i,c} adalah label one-hot dan s = {{C.base.train.loss.dice_smooth|f0}} adalah
konstanta penghalus. Karena setiap kelas berbobot sama dalam rata-rata ini, suku Dice mengimbangi dominasi kelas besar
dalam suku cross-entropy.

@eq dice: L_{Dice} = 1 − (1/|Cₚ|) Σ_{c ∈ Cₚ} (2 Σ_{i} p_{i,c} g_{i,c} + s) / (Σ_{i} p_{i,c} + Σ_{i} g_{i,c} + s)

Evaluasi mengikuti {eq:iou} dan {eq:miou}, dengan TP_{c}, FP_{c}, dan FN_{c} adalah jumlah piksel positif benar,
positif palsu, dan negatif palsu kelas c yang diakumulasi atas semua citra uji, dan C = {{C.classes.num_classes|int}}
adalah jumlah kelas. Skor Dice per kelas adalah 2TP_{c} / (2TP_{c} + FP_{c} + FN_{c}), dan mDice adalah rata-ratanya atas
kelas.

@eq iou: IoU_{c} = TP_{c} / (TP_{c} + FP_{c} + FN_{c})

@eq miou: mIoU = (1/C) Σ_{c=1}^{C} IoU_{c}

## 3.3 Dataset

FloodNet-Supervised v1.0 berisi citra UAV berukuran 4000 × 3000 piksel dengan {{C.classes.num_classes|int}} kelas.
Pembagian resmi, yang dipertahankan tanpa perubahan, terdiri atas {{T6.n_images.pixel_fraction_train|int}} citra latih,
{{T6.n_images.pixel_fraction_val|int}} citra validasi, dan {{T6.n_images.pixel_fraction_test|int}} citra uji. ID kelas
diverifikasi terhadap mask berwarna resmi, bukan diambil dari dokumentasi yang hanya mencantumkan daftar kelas tanpa
kode angkanya. Data sangat timpang (Gambar {fig:classes}): Grass menempati {{T6.Grass.pixel_fraction_test|pct1}}% piksel
uji, sedangkan Vehicle dan Pool masing-masing hanya {{T6.Vehicle.pixel_fraction_test|pct2}}% dan
{{T6.Pool.pixel_fraction_test|pct2}}%.

@fig classes G2 full: Porsi piksel tiap kelas pada data latih, validasi, dan uji (skala logaritmik).

Ada tiga sifat data yang penting untuk penafsiran. Pertama, sebagian kelas Background resmi sebenarnya adalah air
banjir; label tidak dikoreksi agar hasil tetap sebanding dengan literatur, dan IoU Background ditafsirkan dengan
hati-hati. Kedua, sebagian citra memiliki tag orientasi EXIF dan mask-nya baru sejajar dengan citra setelah rotasi
diterapkan, sehingga setiap citra dibaca dengan rotasi EXIF. Ketiga, beberapa frame drone yang berurutan jatuh ke
pembagian yang berbeda; pembagian resmi tetap dipertahankan, dan hal ini dilaporkan sebagai potensi kebocoran ringan.
Citra diubah ukurannya menjadi {{C.base.preprocess.cache_width|f0}} × {{C.base.preprocess.cache_height|f0}} piksel
dengan interpolasi area dan mask dengan interpolasi tetangga terdekat, dan semua metrik dihitung pada resolusi ini
terhadap mask yang telah diubah ukurannya.

## 3.4 Metrik Evaluasi dan Analisis Statistik

Metrik utama adalah mIoU uji, yang dihitung per run dari confusion matrix gabungan atas semua citra uji lalu
dirata-rata atas tiga seed (dilaporkan sebagai rerata ± simpangan baku). Metrik pendukung adalah mDice, akurasi piksel,
rerata akurasi kelas, dan IoU per kelas, sesuai rekomendasi terkini [@maierhein2024; @reinke2024]. Untuk setiap model,
selang kepercayaan (CI) 95% mIoU diperoleh dengan bootstrap persentil atas citra uji
({{C.base.stats.bootstrap_resamples|int}} resampel). Resampel yang sama dipakai untuk semua model sehingga CI selisih
bersifat berpasangan.

Model dibandingkan per citra. Untuk setiap citra uji, mIoU citra dirata-rata atas seed, lalu selisih berpasangannya
diuji dengan uji peringkat bertanda Wilcoxon dua sisi [@wilcoxon] dengan membuang selisih nol. Tiga perbandingan yang
direncanakan (M2 − M1, M3 − M1, dan M2 − M3) dikoreksi dengan prosedur Holm [@holm] pada
α = {{C.base.stats.alpha|f2}}. Ukuran efeknya adalah korelasi rank-biserial berpasangan pada {eq:rb}, dengan W^{+} dan
W^{−} adalah jumlah peringkat selisih positif dan negatif [@rainio].

@eq rb: r = (W^{+} − W^{−}) / (W^{+} + W^{−})

Efisiensi diukur sebagai jumlah parameter, GFLOPs (satu multiply–accumulate dihitung dua FLOP), dan latensi median
untuk satu citra {{C.base.preprocess.cache_width|f0}} × {{C.base.preprocess.cache_height|f0}}
({{S.warmup_iters|int}} iterasi pemanasan dan {{S.timed_iters|int}} iterasi terukur) di GPU dengan presisi campuran dan
di CPU dengan presisi tunggal memakai {{S.cpu_threads|int}} thread. Hipotesis H1–H5 pada Bagian 1 beserta aturan
menjawabnya ditetapkan sebelum pelatihan dan sebelum data uji dievaluasi.

## 3.5 Pengaturan Eksperimen

Tabel {tab:setup} memuat perangkat keras, perangkat lunak, dan hiperparameter, yang identik untuk semua model.
Pelatihan memakai potongan acak {{C.base.train.crop_size|f0}} × {{C.base.train.crop_size|f0}} dari citra yang
diskalakan ulang, dengan flip, rotasi 90°, perubahan warna, dan blur Gaussian. Optimizer yang dipakai adalah AdamW
[@loshchilov] dengan warmup linear lalu cosine annealing, dan pelatihan berhenti setelah
{{C.base.train.max_epochs|int}} epoch atau bila mIoU validasi tidak membaik selama
{{C.base.train.early_stopping.patience|int}} epoch. Seed {{C.base.experiment.seeds|list}} dipakai untuk setiap model,
sehingga terdapat sembilan run dengan total waktu pelatihan {{T0.total_train_hours|f1}} jam.

@table setup: Perangkat keras, perangkat lunak, dan konfigurasi pelatihan (identik untuk M1, M2, dan M3).

# 4. HASIL DAN PEMBAHASAN

## 4.1 Perbandingan Utama

Tabel {tab:main} menyajikan hasil uji. M2 mencapai mIoU tertinggi, {{T1.M2.miou_mean|pct2}} ± {{T1.M2.miou_sd|pct2}}%,
diikuti kontrol M3 dengan {{T1.M3.miou_mean|pct2}} ± {{T1.M3.miou_sd|pct2}}% dan M1 dengan
{{T1.M1.miou_mean|pct2}} ± {{T1.M1.miou_sd|pct2}}%. Urutan yang sama berlaku untuk mDice, akurasi piksel, dan rerata
akurasi kelas, dan simpangan baku antar-seed sekitar satu poin untuk setiap model. mIoU uji lebih rendah
{{X.M1.val_minus_test|pct1}}, {{X.M2.val_minus_test|pct1}}, dan {{X.M3.val_minus_test|pct1}} poin daripada mIoU validasi
terbaik untuk M1, M2, dan M3, dengan urutan model yang sama pada kedua himpunan. Kurva pelatihan pada Gambar
{fig:curves} menunjukkan bahwa semua run konvergen; early stopping menghentikan {{T0.M1.early_stopped|int}},
{{T0.M2.early_stopped|int}}, dan {{T0.M3.early_stopped|int}} dari tiga run M1, M2, dan M3.

@table main: Hasil uji pada FloodNet ({{T6.n_images.pixel_fraction_test|int}} citra, {{C.classes.num_classes|int}}
kelas; rerata ± sd atas tiga seed; CI = bootstrap berpasangan 95%). Model terbaik disorot.

@fig curves G5 full: Loss latih, loss validasi, dan mIoU validasi per epoch untuk setiap run; penanda menunjukkan
epoch terpilih (mIoU validasi terbaik).

Uji statistik pada Tabel {tab:stats} menegaskan bahwa selisih tersebut bukan kebetulan. M2 lebih baik daripada M1
sebesar {{T3.M2-M1.miou_diff|spct2}} poin (CI 95% {{T3.M2-M1.ci_low|spct2}} hingga {{T3.M2-M1.ci_high|spct2}}) dan
memiliki mIoU lebih tinggi pada {{T3.M2-M1.wins_b|int}} dari {{T6.n_images.pixel_fraction_test|int}} citra uji,
berbanding {{T3.M2-M1.wins_a|int}} citra yang lebih baik untuk M1 (p Holm {{T3.M2-M1.p_holm|p}},
r = {{T3.M2-M1.rank_biserial|f2}}). Dengan demikian H1, yang memprediksi DeepLabV3+ dengan ResNet-50 setara atau lebih
baik daripada U-Net dengan ResNet-34, didukung.

@table stats: Perbandingan berpasangan pada citra uji (uji peringkat bertanda Wilcoxon pada mIoU per citra yang
dirata-rata atas seed, koreksi Holm atas tiga perbandingan; CI = bootstrap berpasangan 95% selisih mIoU).

## 4.2 Kinerja per Kelas dan Kekeliruan

Tabel {tab:perclass} dan Gambar {fig:classiou} merinci hasil per kelas. Keunggulan M2 atas M1 terbesar ada pada
Background ({{T2.Background.M2_minus_M1_diff|spct1}} poin), diikuti Road Flooded
({{T2.Road Flooded.M2_minus_M1_diff|spct1}}) dan Water ({{T2.Water.M2_minus_M1_diff|spct1}}). Vehicle sedikit membaik
({{T2.Vehicle.M2_minus_M1_diff|spct1}}), sedangkan U-Net sedikit lebih baik pada Pool
({{T2.Pool.M2_minus_M1_diff|spct1}}). Untuk kelas yang besar dan jelas, yaitu Building Flooded, Building Non-Flooded,
Road Non-Flooded, Tree, dan Grass, ketiga model hanya berbeda sekitar satu poin. Dengan demikian H3, yang menduga U-Net
lebih baik pada objek kecil berkat skip connection multi-skala, hanya didukung sebagian: keunggulan itu muncul pada
Pool tetapi tidak pada Vehicle, dan kedua selisihnya kecil.

@table perclass: IoU uji per kelas (rerata tiga seed), porsi piksel uji, dan selisih M2 − M1 beserta CI bootstrap
berpasangan 95%. Model terbaik per kelas dicetak tebal.

@fig classiou G3 full: IoU uji per kelas untuk ketiga model (rerata tiga seed ± sd).

Confusion matrix pada Gambar {fig:confusion} menjelaskan selisih pada Background. M1 menebak
{{T2b.M1.Background.Water|pct0}}% piksel Background sebagai Water dan {{T2b.M1.Background.Grass|pct0}}% sebagai Grass,
dibanding {{T2b.M2.Background.Water|pct0}}% dan {{T2b.M2.Background.Grass|pct0}}% untuk M2. Karena sebagian label
Background resmi sebenarnya adalah air banjir, banyak "kesalahan" ini masuk akal secara visual, dan IoU Background M1
({{T2.Background.M1_iou_mean|pct1}}%) lebih mencerminkan derau label daripada kegagalan memahami citra. M1 juga
menebak {{T2b.M1.Road Flooded.Water|pct0}}% piksel jalan tergenang sebagai Water. Kebocoran antara kelompok tergenang
dan tidak tergenang kecil untuk semua model: {{L.M1.f2n|pct1}}% piksel tergenang ditebak tidak tergenang oleh M1,
{{L.M2.f2n|pct1}}% oleh M2, dan {{L.M3.f2n|pct1}}% oleh M3. Dengan Background, Road Flooded, Vehicle, dan Pool sebagai
empat kelas tersulit, H4 didukung sebagian: Building Flooded tidak termasuk kelas tersulit.

@fig confusion G4 full: Confusion matrix uji yang dinormalisasi per baris (seed 42) untuk M1, M2, dan M3.

## 4.3 Decoder versus Encoder

Model kontrol memisahkan dua komponen selisih utama (Tabel {tab:stats}). Mengganti decoder U-Net dengan DeepLabV3+
sambil mempertahankan ResNet-34 (M3 − M1) menaikkan mIoU sebesar {{T3.M3-M1.miou_diff|spct2}} poin (CI 95%
{{T3.M3-M1.ci_low|spct2}} hingga {{T3.M3-M1.ci_high|spct2}}; r = {{T3.M3-M1.rank_biserial|f2}}). Mengganti ResNet-34
dengan ResNet-50 pada decoder DeepLabV3+ yang sama (M2 − M3) menambah {{T3.M2-M3.miou_diff|spct2}} poin (CI 95%
{{T3.M2-M3.ci_low|spct2}} hingga {{T3.M2-M3.ci_high|spct2}}; r = {{T3.M2-M3.rank_biserial|f2}}). Kedua efek signifikan
setelah koreksi Holm, tetapi decoder menyumbang sekitar {{X.decoder_share|pct0}}% dari selisih total dan encoder
sekitar {{X.encoder_share|pct0}}%, dan ukuran efek encoder kecil. H2, yang menyatakan bahwa selisih decoder lebih kecil
daripada selisih penuh M1–M2, secara formal didukung; karena kedua efek bernilai positif, penguraian itu sendiri
merupakan hasil yang lebih informatif.

Analisis lanjutan yang dilakukan setelah hasil uji terlihat, sehingga bersifat eksploratif, mengeluarkan kelas
Background yang bising. Pada sembilan kelas sisanya, mIoU adalah {{X.M1.miou9|pct2}}%, {{X.M2.miou9|pct2}}%, dan
{{X.M3.miou9|pct2}}% untuk M1, M2, dan M3, sehingga selisih M2 − M1 menyusut dari {{T3.M2-M1.miou_diff|pct2}} menjadi
{{X.diff9.M2-M1|pct2}} poin dan efek decoder dari {{T3.M3-M1.miou_diff|pct2}} menjadi {{X.diff9.M3-M1|pct2}} poin.
DeepLabV3+ tetap lebih baik tanpa Background, terutama melalui Road Flooded dan Water, tetapi sekitar separuh
keunggulan utamanya bergantung pada cara model menangani kelas yang labelnya tidak andal.

## 4.4 Efisiensi Komputasi

Tabel {tab:efficiency} dan Gambar {fig:latency} membandingkan biaya model. Dibanding M1, M2 memiliki
{{X.ratio_M2_M1.parameters_million|x2}} parameter dan {{X.ratio_M2_M1.gflops|x2}} GFLOPs, serta
{{X.ratio_M2_M1.accel_ms_median|x2}} lebih lambat di GPU dan {{X.ratio_M2_M1.cpu_ms_median|x2}} lebih lambat di CPU,
sehingga H5 didukung. Biaya relatif terbesar muncul di CPU, yang penting untuk penerapan di perangkat tepi. Kontrol M3
adalah model tercepat di GPU ({{T4.M3.accel_ms_median|f1}} ms, sekitar {{X.M3.fps_accel|f0}} citra per detik) walaupun
GFLOPs-nya hampir sama dengan M1 ({{T4.M3.gflops|f1}} berbanding {{T4.M1.gflops|f1}}). Penjelasan yang mungkin adalah
decoder U-Net menjalankan beberapa konvolusi pada resolusi tinggi sehingga dibatasi oleh lalu lintas memori, bukan
oleh hitungan aritmetika, tetapi dugaan ini belum diuji. Dalam penelitian ini, M3 memberikan keseimbangan akurasi dan
kecepatan terbaik, sedangkan M2 paling akurat.

@table efficiency: Biaya model (input {{C.base.preprocess.cache_width|f0}} × {{C.base.preprocess.cache_height|f0}},
batch 1; latensi median; GPU dengan presisi campuran, CPU dengan presisi tunggal; waktu latih rerata ± sd atas tiga
seed). Model tercepat disorot.

@fig latency G7 full: mIoU uji (rerata ± sd atas seed) terhadap latensi median GPU dan CPU.

## 4.5 Hasil Kualitatif dan Kasus Gagal

Gambar {fig:examples} memperlihatkan prediksi untuk citra uji yang dipilih otomatis secara merata menurut peringkat
mIoU per citra. Semua model menangkap tata letak umum bangunan, jalan, pohon, dan air, dan perbedaannya terpusat pada
batas air, jalan tergenang, dan objek kecil. Gambar {fig:failures} memperlihatkan lima citra uji dengan skor terendah
untuk M2. Pemeriksaan semua kasus gagal pada resolusi penuh menunjukkan penyebab yang berulang: semak rapat yang dilabel
Grass tetapi ditebak Tree karena FloodNet tidak memiliki kelas semak; tanah gelap berlumpur yang ditebak Water; air
banjir yang dilabel Background; dan satu citra yang hampir seluruhnya dilabel Water padahal sebagian adalah halaman
rumput, dengan pantulan matahari di permukaan air yang juga ditebak Background. Beberapa galat ini merupakan masalah
anotasi, bukan galat model, sejalan dengan laporan bahwa label piksel penginderaan jauh pasti mengandung derau di batas
antarkelas [@noisyann2025].

@fig examples G6 full: Contoh prediksi uji (seed 42) dari M1, M2, dan M3 beserta mIoU per citra.

@fig failures G8_M2 full: Lima citra uji dengan mIoU terendah untuk M2 (seed 42), beserta mIoU per citra dan reratanya
atas seed.

## 4.6 Pembahasan dan Perbandingan dengan Literatur

Tabel {tab:literature} menempatkan hasil penelitian ini di samping angka FloodNet yang telah dipublikasikan.
Perbandingan langsung tidak dimungkinkan: studi-studi tersebut memakai sembilan atau sepuluh kelas, pembagian data
sendiri atau resmi, citra validasi atau uji, dan ukuran input dari 224 × 224 hingga 713 × 713 piksel, dan semuanya
melaporkan satu kali pelatihan. Skor sepuluh kelas kami pada data uji resmi dengan
{{C.base.preprocess.cache_width|f0}} × {{C.base.preprocess.cache_height|f0}} piksel lebih rendah daripada beberapa
skor validasi yang dilaporkan, tetapi diukur pada himpunan terpisah yang lebih sulit dengan kelas Background yang
bising tetap disertakan. Hasil U-Net dan DeepLabV3+ kami berselisih jauh lebih kecil daripada dalam perbandingan satu
kali pelatihan, yang baseline U-Net-nya lebih rendah sekitar delapan [@khan] atau tiga puluh [@ic2sda2025] poin. Hal ini
mengisyaratkan bahwa sebagian selisih besar pada studi sebelumnya berasal dari perbedaan protokol dan variasi antar-run,
bukan dari arsitekturnya sendiri [@akesson].

@table literature: Hasil segmentasi FloodNet yang telah dipublikasikan dan hasil penelitian ini. Angka tidak dapat
dibandingkan langsung karena kelas, pembagian data, himpunan evaluasi, dan ukuran input berbeda; baris sembilan kelas
penelitian ini tanpa Background (eksploratif, Bagian 4.3); t/d = tidak dilaporkan.

Perbedaan dengan studi pertanian terkendali, yang tidak menemukan perbedaan signifikan antara U-Net dan DeepLabV3+
dengan encoder ResNet-34 yang sama [@controlled2026], cukup informatif. Kedua studi memakai encoder yang sama, tiga
seed, dan uji Wilcoxon, tetapi penelitian ini menguji {{T6.n_images.pixel_fraction_test|int}} pasangan citra uji,
bukan sekumpulan kecil tile, dan citra pascabanjir memuat badan air luas dengan batas yang ambigu, tempat konteks
multi-skala ASPP tampaknya membantu. Hasil per kelas mendukung tafsiran ini karena keunggulan terpusat pada Water, Road
Flooded, dan bagian Background yang menyerupai air, sedangkan objek kecil tidak diuntungkan oleh arsitektur mana pun.
Temuan ini sejalan dengan laporan bahwa DeepLabV3+ unggul pada segmentasi air dengan encoder tetap [@mahmoudnia] dan
bahwa backbone ResNet-50 merupakan pilihan kuat untuk delineasi banjir dari citra UAS [@nhres2025], sedangkan efek
encoder yang kecil sesuai dengan selisih antar-arsitektur yang tidak besar dalam pemetaan genangan [@kaushik].

Penelitian ini memiliki keterbatasan. Hanya dua decoder dan dua encoder yang dibandingkan, dengan satu loss dan satu
set hiperparameter yang tidak disetel per model. Label resmi mengandung derau, terutama pada Background, dan tidak
dikoreksi. Evaluasi dilakukan pada {{C.base.preprocess.cache_width|f0}} × {{C.base.preprocess.cache_height|f0}}
piksel, bukan resolusi asli, latensi diukur pada satu GPU laptop, dan analisis tanpa Background bersifat post hoc.
Terakhir, hasil ini hanya mencakup satu kejadian banjir, dan generalisasi lintas domain masih merupakan masalah terbuka
[@aifloodsense2026].

# 5. KESIMPULAN

Penelitian ini membandingkan U-Net dengan ResNet-34 dan DeepLabV3+ dengan ResNet-50 untuk segmentasi
{{C.classes.num_classes|int}} kelas citra UAV pascabanjir dengan protokol terkendali pada pembagian resmi FloodNet,
tiga seed per model, satu kali pemakaian data uji, dan statistik berpasangan per citra. DeepLabV3+ dengan ResNet-50
mencapai mIoU uji {{T1.M2.miou_mean|pct2}}% dibanding {{T1.M1.miou_mean|pct2}}% untuk U-Net, keunggulan signifikan
sebesar {{T3.M2-M1.miou_diff|pct2}} poin. Model kontrol DeepLabV3+ ResNet-34 menunjukkan bahwa sekitar
{{X.decoder_share|pct0}}% keunggulan tersebut berasal dari decoder dan sekitar {{X.encoder_share|pct0}}% dari encoder
yang lebih dalam, serta bahwa sekitar separuh keunggulan utama bergantung pada kelas Background yang labelnya bising.

Bagi praktisi, decoder DeepLabV3+ adalah pilihan yang lebih berharga, dan varian ResNet-34 memberikan akurasi hampir
setara ResNet-50 dengan latensi GPU terendah di antara ketiga model. Kendaraan dan kolam tetap sulit bagi semua model,
yang menunjukkan bahwa penanganan objek kecil dan label yang lebih bersih adalah kunci perbaikan berikutnya. Penelitian
lanjutan perlu menguji lebih banyak arsitektur dan loss dengan protokol yang sama, mengevaluasi pada resolusi penuh dan
pada kejadian banjir lain, serta mengukur latensi pada perangkat keras UAV tertanam.

#! UCAPAN TERIMA KASIH

Penulis berterima kasih kepada pembuat dataset FloodNet yang telah menyediakan citra dan anotasinya secara terbuka.

#! KONFLIK KEPENTINGAN

Penulis menyatakan tidak ada konflik kepentingan.

#! PERNYATAAN KETERSEDIAAN DATA

Dataset FloodNet-Supervised v1.0 tersedia dari penyedia aslinya. Kode, berkas konfigurasi, hasil per run, dan skrip
yang menghasilkan setiap tabel dan gambar dalam naskah ini akan tersedia secara publik di GitHub saat naskah
diterbitkan.

#! DAFTAR PUSTAKA
