---
title: "U-Net versus DeepLabV3+ untuk Segmentasi Semantik Multikelas Citra UAV Pascabanjir pada FloodNet"
running_title: "U-Net versus DeepLabV3+ pada FloodNet"
authors: "[Nama Penulis Pertama]^1^, [Nama Penulis Kedua]^1,*^"
affiliations:
  - "¹ [Nama Departemen, Nama Universitas, Kota, Kode Pos, Negara]"
contact: "E-mail: [penulis.pertama@universitas.ac.id]  |  *[penulis.korespondensi@universitas.ac.id]"
dateline: "Tanggal naskah: 31 Desember 2026"
keywords: [DeepLabV3+, drone, FloodNet, segmentasi semantik, U-Net]
abstract: >-
  Citra udara yang diambil dengan drone (unmanned aerial vehicle, UAV) setelah banjir membantu
  penilaian kerusakan secara cepat, tetapi
  perbandingan arsitektur segmentasi pada data ini umumnya hanya memakai satu kali pelatihan dan protokol yang tidak
  setara. Penelitian ini bertujuan menentukan apakah DeepLabV3+ mengungguli U-Net untuk segmentasi semantik
  {{C.classes.num_classes|int}} kelas pada citra pascabanjir dan seberapa besar selisihnya berasal dari head, bukan dari
  encoder. U-Net ResNet-34, DeepLabV3+ ResNet-50, dan kontrol DeepLabV3+ ResNet-34 dilatih dengan satu protokol dan tiga
  seed per model pada FloodNet ({{E.data.n_total|int}} citra; pembagian resmi {{T6.n_images.pixel_fraction_train|int}}
  citra latih, {{T6.n_images.pixel_fraction_val|int}} validasi, dan {{T6.n_images.pixel_fraction_test|int}} uji).
  Selisih diuji per citra dengan uji peringkat bertanda Wilcoxon, koreksi Holm, dan selang kepercayaan (CI) bootstrap.
  DeepLabV3+ ResNet-50 mencapai mean intersection over union (mIoU) uji {{T1.M2.miou_mean|pct2}}% dibanding
  {{T1.M1.miou_mean|pct2}}% untuk U-Net ({{T3.M2-M1.miou_diff|spct2}} poin, CI 95% {{T3.M2-M1.ci_low|pct2}} hingga
  {{T3.M2-M1.ci_high|pct2}}; p Holm {{T3.M2-M1.p_holm|p}}). Pada jalur melalui model kontrol, head menyumbang sekitar
  {{X.decoder_share|pct0}}% dari selisih ini. Dalam analisis post hoc, efek encoder belum dapat dipisahkan dari variasi
  antar-seed, dan tanpa kelas Background yang labelnya bising selisih turun menjadi {{X.diff9.M2-M1|pct2}} poin. Median
  waktu inferensi per citra pada unit pemrosesan grafis laptop adalah {{T4.M1.accel_ms_median|f1}} ms untuk U-Net,
  {{T4.M2.accel_ms_median|f1}} ms untuk DeepLabV3+ ResNet-50, dan {{T4.M3.accel_ms_median|f1}} ms untuk kontrol. Pada
  dataset ini, head DeepLabV3+, bukan kedalaman encoder, memberikan manfaat yang kokoh. Hasil terbatas pada satu kejadian
  banjir dan satu pembagian data resmi, sehingga generalisasi ke banjir lain belum diuji.
---

# 1. PENDAHULUAN

Banjir termasuk bencana alam yang paling sering terjadi dan paling merusak, dan dampaknya paling berat di wilayah
dengan infrastruktur pemantauan yang minim [@nearing]. Pembelajaran mendalam berbasis satelit kini mampu memetakan
luas banjir dalam skala global [@misra], dan kecerdasan buatan makin banyak dipasang dalam sistem peringatan dini dan
risiko multi-bahaya [@reichstein]. Namun, pengamatan satelit sering terhalang awan saat kejadian berlangsung, dan
resolusi spasialnya terlalu kasar untuk membedakan jalan tergenang dari jalan yang utuh [@tao; @zhangm]. Karena itu,
alternatif pembelajaran mesin bagi model hidrodinamika yang mahal komputasinya mulai banyak dikaji untuk pemetaan
genangan [@silwal].

Drone (unmanned aerial vehicle, UAV) menutup celah ini karena dapat mengambil citra
beresolusi sentimeter tidak lama setelah bencana [@munawar]. Segmentasi semantik memberi label pada setiap piksel, sehingga
wilayah tergenang dapat diukur dan ditentukan letaknya, bukan hanya dideteksi. Jaringan saraf konvolusional (CNN) untuk segmentasi semantik merupakan cara paling praktis untuk
mengubah citra tersebut menjadi peta air, bangunan rusak, dan jalan terputus [@adikari], dan kondisi lapangan mendukung
model yang dapat berjalan dekat sensor karena infrastruktur cloud mungkin tidak tersedia [@hernandez]. FloodNet, dataset
UAV pasca-Badai Harvey dengan label tingkat piksel untuk bangunan dan jalan tergenang maupun tidak, air, kendaraan,
kolam, pohon, dan rumput, telah menjadi tolok ukur rujukan untuk tugas ini [@rahnemoonfar], dilengkapi dataset lain
seperti RescueNet [@rescuenet].

U-Net [@ronneberger] dan DeepLabV3+ [@chen2018] adalah dua baseline yang paling sering dipakai pada FloodNet dan pada
citra banjir secara umum, tetapi hasil perbandingan yang dipublikasikan sangat berbeda. Pada FloodNet saja, selisih
keduanya yang dilaporkan berkisar dari sekitar delapan [@khan] hingga sekitar tiga puluh [@ic2sda2025] poin
mean intersection over union (mIoU), dengan ukuran input, pembagian data, jumlah kelas, dan himpunan evaluasi yang berbeda-beda. Sebagian
perbandingan tidak menyebut encoder-nya [@rahnemoonfar], dan perbandingan yang memakai encoder yang sama tidak menguji
seberapa besar kontribusi tiap komponen, sehingga tidak jelas komponen mana yang menyebabkan selisih. Selain itu, hampir semuanya hanya melaporkan satu kali pelatihan per model, padahal efek acak
selama pelatihan saja dapat mengubah urutan model segmentasi [@akesson].

Penelitian yang paling dekat memperlihatkan kedua masalah tersebut. Sebuah studi konferensi membandingkan U-Net dan
DeepLabV3+ pada FloodNet dengan encoder ResNet-50 yang sama, tetapi hanya melaporkan satu kali pelatihan dan skor
validasi [@ic2sda2025]. Studi lain melatih ketiga konfigurasi yang dikaji di sini, yaitu U-Net dengan ResNet-34 serta
DeepLabV3+ dengan ResNet-34 dan ResNet-50, tetapi pada pembagian data acak dan tanpa pelatihan berulang atau uji statistik
[@aydin2026]. Perbandingan terkendali terbaru dengan encoder yang sama, tiga seed, dan uji Wilcoxon tidak
menemukan perbedaan signifikan antara U-Net dan DeepLabV3+ pada tile UAV pertanian [@controlled2026]. Pada FloodNet, tiga
seed [@wutao2026] dan uji berpasangan [@preetha] baru dilaporkan secara terpisah dan untuk model lain. Karena itu, celah
penelitiannya spesifik: kami tidak menemukan perbandingan pada FloodNet yang menggabungkan pelatihan berulang, uji
statistik berpasangan pada data uji resmi, dan model kontrol yang memisahkan head segmentasi dari encoder. Tujuan
penelitian ini adalah menutup celah tersebut dengan mengukur apakah, dan melalui komponen mana, DeepLabV3+ mengungguli
U-Net pada citra UAV pascabanjir ketika semua model memakai alur data, loss, optimizer, jadwal laju belajar, dan aturan
checkpoint yang sama, dan data uji dipakai satu kali. Lima rumusan masalah (RQ1–RQ5) dan lima hipotesis (H1–H5) ditulis
sebelum pelatihan dalam protokol bertanggal yang dicatat dengan version control (git), dan dijawab di Bagian 4:

- **RQ1.** Seberapa akurat U-Net dengan ResNet-34 (M1) dan DeepLabV3+ dengan ResNet-50 (M2) menyegmentasi
  {{C.classes.num_classes|int}} kelas FloodNet? Rumusan masalah ini deskriptif dan tidak memiliki hipotesis.
- **RQ2.** Apakah perbedaan kedua model signifikan secara statistik? **H1:** M2 mencapai mIoU setidaknya setara M1, berkat
  konteks multi-skala dari atrous spatial pyramid pooling (ASPP) dan encoder yang lebih besar.
- **RQ3.** Seberapa besar perbedaan itu berasal dari head DeepLabV3+ dan seberapa besar dari encoder? **H2:** dengan encoder
  ResNet-34 yang sama, selisih akibat head (model kontrol M3 dibanding M1) lebih kecil daripada selisih penuh antara M2
  dan M1.
- **RQ4.** Kelas mana yang paling sulit, dan kesalahan apa yang paling sering terjadi? **H3:** U-Net lebih baik pada objek
  kecil atau tipis, yaitu kendaraan dan kolam, berkat skip connection multi-skala (tepi jalan, yang juga disebut saat
  hipotesis ditulis, tidak memiliki metrik khusus sehingga tidak dinilai). **H4:** kelas tersulit adalah kendaraan, kolam,
  dan kelas tergenang yang harus dibedakan dari pasangan tidak tergenangnya (Building Flooded dan Road Flooded).
- **RQ5.** Bagaimana kompromi antara akurasi dan kecepatan? **H5:** M2 lebih berat dan lebih lambat daripada M1.

Jawaban atas rumusan masalah tersebut menghasilkan kontribusi berikut.

- Perbandingan terkendali dengan banyak seed antara U-Net dengan ResNet-34 dan DeepLabV3+ dengan ResNet-50 untuk
  segmentasi {{C.classes.num_classes|int}} kelas pada data uji resmi FloodNet, dengan uji Wilcoxon berpasangan per
  citra, koreksi Holm, dan selang kepercayaan bootstrap berpasangan.
- Penguraian selisih keseluruhan menjadi efek head dan efek encoder melalui model kontrol DeepLabV3+ ResNet-34 yang
  berangkat dari bobot encoder ImageNet yang sama dengan U-Net dan memakai head yang sama dengan DeepLabV3+ ResNet-50.
- Analisis per kelas dan analisis galat yang menelaah seberapa besar perbedaan model bergantung pada kelas yang labelnya
  bising, disertai perbandingan akurasi dan efisiensi (parameter, giga floating-point operations (GFLOPs), serta latensi GPU dan CPU).

Ruang lingkup penelitian ini sengaja dibatasi. Penelitian mencakup satu dataset dari satu kejadian banjir, dua decoder,
dua encoder, dan citra RGB berukuran {{C.base.preprocess.cache_width|f0}} × {{C.base.preprocess.cache_height|f0}} piksel;
penelitian ini tidak mengusulkan arsitektur baru dan tidak menguji banjir, sensor, atau perangkat keras tertanam lain.
Bagian 2 mengulas penelitian terkait dan merumuskan celah penelitian, Bagian 3 menguraikan metode, Bagian 4 menyajikan
dan membahas hasil, dan Bagian 5 berisi kesimpulan dan saran.

# 2. PENELITIAN TERKAIT

## 2.1 Segmentasi Banjir dari Citra UAV dan FloodNet

FloodNet menyediakan citra UAV beresolusi tinggi yang diambil setelah Badai Harvey dengan anotasi tingkat piksel, dan
baseline aslinya melaporkan mIoU uji 42,61%, 61,53%, dan 79,69% untuk ENet, DeepLabV3+, dan PSPNet pada sembilan kelas
[@rahnemoonfar]. Sejak itu muncul dataset UAV pascabencana lain, antara lain RescueNet [@rescuenet]; AIFloodSense, yang
mencakup kejadian banjir di banyak negara untuk mengatasi keragaman geografis dataset sebelumnya yang terbatas
[@aifloodsense2026]; DeepFlood, yang menggabungkan data udara dan synthetic aperture radar (SAR) serta menyoroti vegetasi tergenang sebagai salah
satu kategori tersulit [@fawakherji]; BlessemFlood21 untuk air banjir sungai [@polushko]; dan citra udara pasca-Badai
Helene untuk estimasi puing [@debris2025]. FloodNet juga dipakai untuk klasifikasi citra banjir di tingkat citra
[@floodclass2023] dan untuk prediksi kerusakan bangunan multikelas dengan transformer semi-supervised
[@semisupdamage2023].

Untuk segmentasi semantik pada FloodNet, Khan dan Basalamah membandingkan model berbentuk U multi-skala dengan U-Net,
DeepLabV3+, dan PSPNet pada sembilan kelas dengan pembagian latih/validasi 70/30 [@khan], dan SegFormer mengungguli UNet, SegNet, PSPNet, serta
DeepLabV3+ pada FloodNet dan RescueNet [@icrai2023]. Model berbasis transformer melaporkan mIoU validasi 75,1%
(SwinSegFormer) [@shaheen] dan 84,1% (Swin Transformer dengan DenseCRF dan augmentasi saat uji pada 224 × 224 piksel)
[@preetha], sedangkan UNet++ semi-supervised mencapai sekitar 77% mIoU validasi pada tugas sepuluh kelas
[@floodlens2026]. Optimasi hiperparameter U-Net hibrida secara metaheuristik telah diusulkan untuk mengurangi objek kecil
yang terlewat dan kekeliruan antara kelas tergenang dan tidak tergenang [@ingarss2025], dan perbandingan U-Net dengan DeepLabV3+ yang
sama-sama memakai encoder ResNet-50 melaporkan mIoU validasi 37,7% dan 67,8% dari satu kali pelatihan [@ic2sda2025].
Hernández dkk. membandingkan PSPNet, DeepLabV3, dan U-Net dengan tiga encoder yang sama dan mengukur inferensi di perangkat
tepi [@hernandez]. Aydin dkk. memperoleh mIoU 54,99% untuk U-Net dengan ResNet-34, 68,87% untuk DeepLabV3+ dengan ResNet-34,
dan 64,46% untuk DeepLabV3+ dengan ResNet-50 pada pembagian acak 70/15/15 [@aydin2026]. Wu dan Tao mengevaluasi transformer
yang tahan rotasi pada data uji resmi dengan tiga seed dan tidak melaporkan uji signifikansi [@wutao2026].
Studi banjir UAV lain membahas segmentasi tanpa supervisi berbasis warna [@simantiris], segmentasi interaktif berbasis
prompt saat anotasi langka [@shi], segmentasi objek terdampak seperti jalan dan bangunan tergenang [@sui], atensi
transformer multi-skala untuk latar yang ramai [@charandabi], dan segmentasi banjir biner dengan attention U-Net
[@aini]. Jaringan fusi data SAR dan digital elevation model (DEM) yang juga bernama FloodNet [@lgrsfloodnet2025] tidak berkaitan dengan dataset yang
dipakai di sini.

## 2.2 Keluarga U-Net dan DeepLab pada Data Banjir dan Air

U-Net adalah jaringan encoder–decoder yang skip connection-nya meneruskan fitur beresolusi tinggi ke decoder
[@ronneberger], dan rancangannya yang modular menjadikannya arsitektur segmentasi yang paling luas dipakai
[@azad2024]. DeepLab memperkenalkan konvolusi atrous, yang merenggangkan tap filter untuk memperluas bidang
reseptif tanpa menurunkan resolusi, dan ASPP, yang menerapkan beberapa laju atrous secara paralel untuk menangkap konteks
multi-skala [@chen2017deeplab]; DeepLabV3+ menambahkan decoder ringan dengan konvolusi separable [@chen2018]. Pada
citra udara, DeepLabV3+ diuntungkan oleh ASPP tetapi kehilangan detail saat upsampling [@lgrsdlv3], sehingga muncul
varian berbasis atensi [@wangyan]. Kedua keluarga biasanya memakai encoder residual [@he2016], dan ensemble U-Net dengan
backbone berbeda telah diterapkan pada data penginderaan jauh termasuk citra UAV [@unetensemble2024]. Citra UAV
memuat objek dengan skala yang sangat beragam sehingga penggabungan fitur tingkat rendah dan tinggi secara langsung
menurunkan presisi [@uavseg2025]; ketimpangan kelas, objek kecil, dan batas yang rumit memperberat tugas
[@mambauav2024]; dan downsampling atau pemotongan citra resolusi tinggi mengorbankan detail atau konteks global
[@ovssuav2025]. Rancangan real-time seperti UNet-ResNet18 dengan atensi global–lokal ditujukan untuk penerapan pada
platform UAV [@glia2025]. Survei dan perbandingan yang lebih luas mencakup segmentasi penginderaan jauh [@huang],
pembelajaran dari sedikit sampel berlabel [@yua], serta transformer versus CNN untuk tutupan lahan [@chenm].

Perbandingan langsung pada data banjir dan air tidak sepakat soal pemenang. UNet dengan encoder EfficientNet
mengungguli SegNet dan DeepLabV3+ untuk segmentasi banjir [@karci], dan ResNet-50 menjadi backbone DeepLabV3+ terbaik untuk delineasi banjir
dari citra unmanned aerial system (UAS) [@nhres2025]. Dengan encoder ResNet-34 yang sama dan protokol identik, DeepLabV3+ menjadi yang terbaik
dari empat arsitektur untuk segmentasi badan air [@mahmoudnia]. Segmentasi air sungai dipersulit oleh pantulan langit
dan warna air yang beragam [@moghimi]; Segment Anything Model (SAM) yang disetel ulang (fine-tuned) mengungguli U-Net pada pemetaan banjir dari citra udara
[@shokati]; dan dalam pemetaan genangan, model fondasi geospasial terbaik hanya sekitar 4% lebih baik daripada U-Net
pada validasi silang [@kaushik]. Pada pemetaan padi dari Sentinel-2, DeepLabV3 lebih akurat daripada U-Net dan Swin Transformer paling baik
[@ricecomp2023], sedangkan pada data banjir SAR NovaSAR-1 dan Sentinel-1 U-Net sedikit mengungguli PSPNet dan DeepLabV3 [@andrew]
serta mengungguli DeepLabV3 dan Mask R-CNN [@toma], walaupun hamburan balik SAR berbeda dari citra RGB drone.
Protokol yang paling dekat dengan penelitian ini adalah perbandingan terkendali U-Net, DeepLabV3, dan DeepLabV3+
dengan encoder ResNet-34 yang sama, pembagian data tetap, tiga seed, dan uji Wilcoxon pada tile UAV pertanian; studi
itu tidak menemukan perbedaan signifikan antar-arsitektur dengan loss cross-entropy, dan U-Net paling tidak stabil
antar-seed ketika penyeimbangan kelas diterapkan [@controlled2026].

## 2.3 Ketimpangan Kelas dan Praktik Evaluasi

Loss segmentasi umumnya berbasis cross-entropy, Dice, atau gabungan keduanya, dan ketahanannya terhadap ketimpangan
kelas berbeda-beda [@yeung2022]. Loss Dice diperkenalkan untuk mengatasi ketimpangan antara objek dan latar
[@milletari], dan survei terbaru memasangkan loss dengan metrik serta rancangan multi-loss untuk data timpang
[@terven2025]. Dalam penginderaan jauh, ketimpangan kelas dan anotasi yang tidak lengkap, ketika objek tak berlabel
menjadi contoh negatif, merusak pelatihan [@imbalancers2026], dan anotasi tingkat piksel pasti mengandung derau,
terutama di batas antarkelas [@noisyann2025]. Untuk evaluasi, rekomendasi konsensus mengutamakan intersection over union (IoU) dan Dice untuk
segmentasi semantik dan menganjurkan selang kepercayaan pada metrik [@maierhein2024] (rumus metrik yang dipakai diberikan di Bagian 3.2), studi Delphi mengatalogkan jebakan
dalam pemilihan metrik [@reinke2024], dan panduan lain menjelaskan cara memilih uji statistik saat membandingkan model
[@rainio]. Keacakan pelatihan saja, yang dikaji pada 50 seed nnU-Net, membuat perbandingan dengan satu kali pelatihan
tidak andal [@akesson], dan tolok ukur model segmentasi ringan mulai melaporkan beberapa seed bersama latensi
[@edgebench2026].

## 2.4 Celah Penelitian

Tabel {tab:prior} merangkum studi yang paling dekat dengan penelitian ini: sepuluh studi yang melaporkan hasil segmentasi
pada FloodNet dan dua perbandingan terkendali dengan encoder yang sama pada jenis citra lain.

@table prior: Penelitian terdahulu yang paling dekat: metode, data, hasil utama, dan keterbatasan. Untuk studi yang hanya
dapat dibaca abstraknya, keterbatasan ditulis sebatas yang tampak dari abstrak. Skor tidak dapat dibandingkan langsung
karena kelas, pembagian data, dan ukuran input berbeda.

Ada tiga celah dari Tabel {tab:prior} dan ulasan di atas. Pertama, perbandingan U-Net dan DeepLabV3+ pada FloodNet memakai pembagian data,
himpunan kelas, ukuran input, dan himpunan evaluasi yang berbeda, dan tidak ada yang melaporkan banyak seed atau uji
statistik berpasangan pada data uji resmi. Kedua unsur itu sudah ada pada FloodNet, tetapi terpisah dan untuk model lain: tiga
seed untuk transformer yang tahan rotasi [@wutao2026], dan uji berpasangan per citra untuk Swin Transformer pada data validasi,
dengan skor pembanding yang diambil dari artikel lain [@preetha]. Kedua, beberapa perbandingan memakai encoder yang sama
[@hernandez; @ic2sda2025; @aydin2026], dan salah satunya memuat ketiga konfigurasi yang dikaji di sini [@aydin2026], tetapi
tidak ada yang mengukur seberapa besar selisihnya berasal dari head dan seberapa besar dari encoder, atau apakah tiap bagian
itu melampaui variasi antar-run pelatihan. Ketiga, beberapa studi melaporkan biaya model [@hernandez; @wutao2026], tetapi tidak
bersama perbandingan U-Net dan DeepLabV3+ yang diuji secara statistik pada pembagian resmi. Penelitian ini mengisi celah tersebut dengan menggabungkan
encoder yang sama dan protokol identik dengan pelatihan berulang, uji berpasangan pada data uji resmi, dan biaya model.
Kebaruannya terletak pada gabungan ini, bukan pada salah satu unsurnya. Sejauh penelusuran kami, ini adalah
studi FloodNet pertama yang menggabungkan
perbandingan berpasangan banyak seed pada data uji resmi, penguraian efek head dan encoder, dan analisis efisiensi.

# 3. METODOLOGI

## 3.1 Gambaran Kerangka Kerja

Gambar {fig:pipeline} merangkum kerangka kerja penelitian. Citra dan mask dari pembagian resmi FloodNet diubah
ukurannya satu kali lalu disimpan sebagai cache, citra latih diaugmentasi saat pelatihan, dan setiap model dilatih tiga
kali dengan seed berbeda. Checkpoint dengan mIoU validasi tertinggi disimpan, dan hanya checkpoint ini yang dievaluasi
satu kali pada citra uji penuh. Bagian bawah Gambar {fig:pipeline} memperlihatkan desain perbandingan. M1 (U-Net dengan
ResNet-34) dan M2 (DeepLabV3+ dengan ResNet-50) adalah dua model utama. M3 (DeepLabV3+ dengan ResNet-34) adalah model
kontrol yang berbagi bobot encoder dengan M1 dan berbagi head dengan M2. Karena itu M3 − M1 mengukur efek mengganti
decoder U-Net dengan head DeepLabV3+, M2 − M3 mengukur efek encoder yang lebih dalam, dan jumlah keduanya sama dengan
M2 − M1 secara konstruksi. Penguraian ini mengikuti satu jalur (M1 → M3 → M2): karena U-Net dengan ResNet-50 tidak
dilatih, interaksi decoder dan encoder tidak diukur, dan porsinya bisa berbeda pada jalur lain.

@fig pipeline G1 full: Gambaran penelitian. (a) Alur data, pelatihan, dan evaluasi; semua nilai dibaca dari berkas
konfigurasi. (b) Desain perbandingan terkendali: kontrol M3 berbagi bobot encoder dengan M1 dan head dengan M2.

Ketiga model dibangun dengan pustaka segmentation-models-pytorch [@smp] di atas PyTorch [@paszke], dengan encoder yang
diinisialisasi dari bobot ImageNet [@deng2009]. Decoder U-Net memiliki lima tahap upsampling dengan lebar kanal
{{C.models.m1_unet_r34.arch_params.decoder_channels|list}} dan skip connection dari empat tahap encoder pada stride 2 hingga 16.
Kedua model DeepLabV3+ memakai output stride {{C.models.m2_deeplab_r50.arch_params.encoder_output_stride|int}}, ASPP
separable dengan {{C.models.m2_deeplab_r50.arch_params.decoder_channels|int}} kanal, satu skip fitur tingkat rendah pada
stride 4, dan upsampling akhir ×{{C.models.m2_deeplab_r50.arch_params.upsampling|int}}. Laju dilatasi ASPP adalah nilai
bawaan pustaka ({{C.models.m2_deeplab_r50.arch_params.decoder_atrous_rates|list}}), bukan laju 6, 12, dan 18 yang dipakai
DeepLabV3+ pada output stride ini [@chen2018]. Untuk mencapai output stride ini, tahap
terakhir ResNet pada model DeepLabV3+ memakai konvolusi berdilatasi sebagai ganti stride 2, sehingga M3 berangkat dari
bobot ImageNet yang sama dengan M1 tetapi encoder-nya membutuhkan {{E.latency.M3.gflops_encoder|f0}}, bukan
{{E.latency.M1.gflops_encoder|f0}} GFLOPs. Kontras M3 − M1 karenanya mencakup seluruh head DeepLabV3+ (output stride,
ASPP separable, dan satu skip tingkat rendah), bukan hanya lapisan decoder. Head ini lebih kecil daripada decoder U-Net
(total parameter M3 {{T4.M3.parameters_million|f2}} juta dibanding {{T4.M1.parameters_million|f2}} juta untuk M1,
yang bobot encoder-nya identik), sehingga keunggulannya tidak berasal dari parameter tambahan, walaupun kontras ini juga mencakup fitur dalam
beresolusi lebih tinggi dari encoder berdilatasi. M2 dan M3 memakai pengaturan
head yang sama dan hanya berbeda pada encoder; lebar masukan ASPP mengikuti encoder. Laju ASPP juga berinteraksi dengan
potongan latih: dengan potongan {{C.base.train.crop_size|f0}} × {{C.base.train.crop_size|f0}}, masukan ASPP saat
pelatihan hanya {{E.aspp_taps.feature_train_h|int}} × {{E.aspp_taps.feature_train_w|int}}, sehingga semua tap di luar
pusat pada cabang laju {{E.aspp_taps.max_rate|int}} jatuh ke padding nol, cabang itu bekerja seperti konvolusi 1 × 1, dan
bobot tap luar-pusatnya tetap pada nilai awal (korelasi dengan inisialisasi, dibulatkan: {{E.aspp_zeroed_val.corr_min_all|f3}}).
Pada ukuran evaluasi (masukan ASPP {{E.aspp_taps.feature_eval_w|int}} × {{E.aspp_taps.feature_eval_h|int}}),
{{E.aspp_taps.eval_rmax|pct0}}% tap tersebut mengenai isi citra.

## 3.2 Formulasi Loss dan Metrik

Semua model meminimalkan jumlah suku cross-entropy (CE) per piksel dan suku soft Dice, seperti pada {eq:loss}, dengan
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

Evaluasi mengikuti {eq:iou} hingga {eq:pa}, dengan TP_{c}, FP_{c}, dan FN_{c} adalah jumlah piksel positif benar,
positif palsu, dan negatif palsu kelas c yang diakumulasi atas semua citra uji, dan C = {{C.classes.num_classes|int}}
adalah jumlah kelas. Metrik utama adalah rerata IoU pada {eq:miou}.

@eq iou: IoU_{c} = TP_{c} / (TP_{c} + FP_{c} + FN_{c})

@eq miou: mIoU = (1/C) Σ_{c=1}^{C} IoU_{c}

Presisi pada {eq:prec} adalah porsi piksel yang diprediksi sebagai kelas c dan memang benar, recall pada {eq:rec} adalah
porsi piksel kelas c yang berhasil ditemukan, dan skor F1 pada {eq:f1} adalah rerata harmonik keduanya.

@eq prec: Presisi_{c} = TP_{c} / (TP_{c} + FP_{c})

@eq rec: Recall_{c} = TP_{c} / (TP_{c} + FN_{c})

@eq f1: F1_{c} = 2 Presisi_{c} Recall_{c} / (Presisi_{c} + Recall_{c}) = 2TP_{c} / (2TP_{c} + FP_{c} + FN_{c})

Pada segmentasi, F1 identik dengan skor Dice, sehingga rerata makro F1 sama dengan mDice, dan rerata makro recall sama
dengan rerata akurasi kelas. Semua rerata atas kelas tidak berbobot (makro). Akurasi piksel diberikan pada {eq:pa}, dengan
N_{px} adalah jumlah piksel uji yang berlabel.

@eq pa: PA = (Σ_{c=1}^{C} TP_{c}) / N_{px}

## 3.3 Dataset

FloodNet-Supervised v1.0 [@rahnemoonfar] (https://github.com/BinaLab/FloodNet-Supervised_v1.0) berisi
{{E.data.n_total|int}} citra UAV dengan {{C.classes.num_classes|int}} kelas,
{{E.data.n_main|int}} berukuran {{E.data.main_size|str}} piksel dan {{E.data.n_other|int}} berukuran
{{E.data.other_size|str}} piksel. Menurut artikel dataset tersebut, citra dikumpulkan oleh petugas tanggap darurat dengan
quadcopter DJI Mavic Pro antara 30 Agustus dan 4 September 2017, setelah Badai Harvey, di Fort Bend County, Texas, dan
wilayah terdampak lain, dan semua penerbangan dilakukan pada ketinggian 200 kaki (sekitar 61 m) di atas permukaan tanah
[@rahnemoonfar]. Pembagian resmi, yang dipertahankan tanpa perubahan, terdiri atas {{T6.n_images.pixel_fraction_train|int}} citra latih,
{{T6.n_images.pixel_fraction_val|int}} citra validasi, dan {{T6.n_images.pixel_fraction_test|int}} citra uji. ID kelas
diverifikasi terhadap mask berwarna resmi, bukan diambil dari dokumentasi yang hanya mencantumkan daftar kelas tanpa
kode angkanya. Data sangat timpang (Gambar {fig:classes}): Grass menempati {{T6.Grass.pixel_fraction_test|pct1}}% piksel
uji, sedangkan Vehicle dan Pool masing-masing hanya {{T6.Vehicle.pixel_fraction_test|pct2}}% dan
{{T6.Pool.pixel_fraction_test|pct2}}%.

@fig classes G2 full: Porsi piksel tiap kelas pada data latih, validasi, dan uji (skala logaritmik).

Label acuan (ground truth) adalah mask yang dirilis bersama dataset; tidak ada label yang dibuat atau diubah dalam
penelitian ini. Mask dianotasi pada platform V7 Darwin secara iteratif dengan pemeriksaan mutu dua tingkat untuk setiap
kelas, yang memerlukan rata-rata sekitar satu jam per citra, dan sebuah bangunan dihitung tergenang bila setidaknya satu
sisinya menyentuh air banjir [@rahnemoonfar]. Artikel tersebut tidak menyebut siapa anotatornya dan tidak melaporkan
kesepakatan antar-anotator. Artikel itu menguraikan 3.200 citra dengan sembilan kelas, sedangkan rilis FloodNet-Supervised v1.0 yang dipakai di
sini berisi {{E.data.n_total|int}} citra dan menambahkan Background sebagai label kesepuluh tanpa mendefinisikannya.

Dataset ini dirilis untuk publik dengan Community Data License Agreement (Permissive). Penelitian ini tidak mengumpulkan
citra baru dan tidak melibatkan partisipan manusia, sehingga persetujuan subjek tidak diperlukan, dan tidak ada upaya
mengidentifikasi orang, kendaraan, atau properti di dalam citra.

Ada tiga sifat data yang penting untuk penafsiran. Pertama, pemeriksaan visual saat pengecekan data menemukan
wilayah berlabel Background yang tampak seperti air banjir. Label tidak diaudit secara sistematis dan tidak dikoreksi
agar hasil tetap sebanding dengan literatur, dan IoU Background ditafsirkan dengan hati-hati; Background hanya muncul
pada {{E.no_bg.n_test_images_with_class|int}} dari {{T6.n_images.pixel_fraction_test|int}} citra uji. Kedua, sebagian citra memiliki tag orientasi exchangeable image file format (EXIF) dan mask-nya baru sejajar dengan citra setelah rotasi
diterapkan, sehingga setiap citra dibaca dengan rotasi EXIF. Ketiga, pembagian resmi membagi frame
satu per satu, bukan per penerbangan, sehingga frame bertetangga dari satu penerbangan jatuh ke pembagian berbeda:
{{E.leakage.n_adjacent|int}} dari {{T6.n_images.pixel_fraction_test|int}} citra uji memiliki citra latih dengan nomor
frame berselisih {{E.leakage.frame_adjacency|int}}. Hash persepsi {{E.leakage.hash_bits|int}} bit menemukan
{{E.leakage.thresholds.t1.n_removed|int}} citra uji dengan pasangan hampir-duplikat di data latih pada jarak Hamming
paling banyak {{E.leakage.thresholds.t1.bits|int}} bit dan {{E.leakage.thresholds.t2.n_removed|int}} pada paling banyak
{{E.leakage.thresholds.t2.bits|int}} bit. Pembagian resmi tetap dipakai agar sebanding, dan kedua hal ini diperiksa di
Bagian 4.5. Citra diubah ukurannya menjadi {{C.base.preprocess.cache_width|f0}} ×
{{C.base.preprocess.cache_height|f0}} piksel dengan interpolasi area dan mask dengan interpolasi tetangga terdekat, yang
menukar detail halus dengan konteks global dan memori [@ovssuav2025]; untuk citra {{E.data.other_size|str}}, hal ini
juga memampatkan lebar sebesar {{E.data.width_compression_other|pct0}}% relatif terhadap tinggi, sama untuk semua
model. Semua metrik dihitung pada resolusi ini terhadap mask yang telah diubah ukurannya, dan pemeriksaan pada resolusi
asli diberikan di Bagian 4.5.

## 3.4 Metrik Evaluasi dan Analisis Statistik

Metrik utama adalah mIoU uji, yang dihitung per run dari confusion matrix gabungan atas semua citra uji lalu
dirata-rata atas tiga seed (dilaporkan sebagai rerata ± simpangan baku). Metrik pendukung adalah rerata makro
presisi, recall, dan F1 (mDice), akurasi piksel, serta IoU, presisi, recall, dan F1 per kelas, sesuai rekomendasi terkini [@maierhein2024; @reinke2024]. Presisi ditambahkan
ke laporan setelah evaluasi uji, tanpa evaluasi kedua karena dihitung dari confusion matrix yang tersimpan; tidak ada
hipotesis atau pemilihan model yang bergantung padanya. Untuk setiap model,
selang kepercayaan (CI) 95% mIoU diperoleh dengan bootstrap persentil atas citra uji
({{C.base.stats.bootstrap_resamples|int}} resampel). Resampel yang sama dipakai untuk semua model sehingga CI selisih
bersifat berpasangan. mIoU satu citra adalah rerata IoU atas kelas yang muncul pada label atau prediksi citra itu,
sehingga kelas yang diprediksi tetapi tidak ada di label dihitung sebagai IoU nol, dan kelas yang tidak muncul di
keduanya dilewati. mIoU gabungan dan mIoU per citra karenanya merupakan besaran yang berbeda: CI bootstrap mengacu pada
mIoU gabungan di Tabel {tab:main}, sedangkan uji Wilcoxon menanyakan apakah satu model mendapat skor lebih tinggi pada
citra uji pada umumnya.

Model dibandingkan per citra. Untuk setiap citra uji, mIoU citra dirata-rata atas seed, lalu selisih berpasangannya
diuji dengan uji peringkat bertanda Wilcoxon dua sisi [@wilcoxon] dengan membuang selisih nol. Tiga perbandingan yang
direncanakan (M2 − M1, M3 − M1, dan M2 − M3) dikoreksi dengan prosedur Holm [@holm] pada
α = {{C.base.stats.alpha|f2}}. Validasi silang k-fold tidak dipakai karena pembagian resmi bersifat tetap dan dipakai
bersama oleh literatur; sebagai gantinya, ketidakpastian diperkirakan dengan mengulang pelatihan memakai tiga seed dan
mengambil ulang citra uji. Ukuran efeknya adalah korelasi rank-biserial berpasangan pada {eq:rb}, dengan W^{+} dan
W^{−} adalah jumlah peringkat selisih positif dan negatif [@kerby]. Karena skor dirata-rata atas seed sebelum diuji,
uji Wilcoxon dan bootstrap citra memperlakukan jaringan yang telah dilatih sebagai tetap dan menggeneralisasi atas citra
uji, bukan atas run pelatihan; variasi antar-seed diperiksa terpisah di Bagian 4.3.

@eq rb: r = (W^{+} − W^{−}) / (W^{+} + W^{−})

Efisiensi diukur sebagai jumlah parameter, GFLOPs (satu multiply–accumulate dihitung dua FLOP), dan latensi median
untuk satu citra {{C.base.preprocess.cache_width|f0}} × {{C.base.preprocess.cache_height|f0}}
({{S.warmup_iters|int}} iterasi pemanasan dan {{S.timed_iters|int}} iterasi terukur) di GPU dengan presisi campuran dan
di CPU dengan presisi tunggal memakai {{S.cpu_threads|int}} thread. Yang diukur hanya komputasi maju (forward pass):
pemuatan model, pembacaan dan normalisasi citra, serta penyimpanan prediksi tidak ikut dihitung. Jumlah citra per detik
(FPS) adalah 1.000 dibagi latensi median dalam milidetik. Rumusan masalah dan hipotesis pada Bagian 1 serta rencana
statistik dicatat dalam protokol proyek sebelum pelatihan (commit repositori 585d596, 14 Desember 2026). Aturan
operasional untuk menjawab tiap hipotesis ditulis setelah pelatihan, ketika skor validasi sudah diketahui, tetapi
sebelum data uji pertama kali dievaluasi (commit e3c0fd1, 15 Desember 2026). Protokol ini tidak didaftarkan ke
registri eksternal.

## 3.5 Pengaturan Eksperimen

Tabel {tab:setup} memuat perangkat keras, perangkat lunak, dan hiperparameter, yang identik untuk semua model.
Pelatihan memakai potongan acak {{C.base.train.crop_size|f0}} × {{C.base.train.crop_size|f0}} dari citra yang
diskalakan ulang, dengan flip, rotasi 90°, perubahan warna, dan blur Gaussian; citra validasi dan uji tidak
diaugmentasi, dan semua citra dinormalisasi dengan statistik kanal ImageNet dari encoder pralatih. Semua lapisan,
termasuk encoder, disetel ulang (fine-tuned). Optimizer yang dipakai adalah AdamW
[@loshchilov] dengan warmup linear lalu cosine annealing, dan pelatihan berhenti setelah
{{C.base.train.max_epochs|int}} epoch atau bila mIoU validasi tidak membaik selama
{{C.base.train.early_stopping.patience|int}} epoch. Seed {{C.base.experiment.seeds|list}} dipakai untuk setiap model,
sehingga terdapat sembilan run dengan total waktu pelatihan {{T0.total_train_hours|f1}} jam. Karena keterbatasan
memori GPU, setiap batch berisi {{C.base.train.batch_size|int}} potongan tanpa akumulasi gradien, dan semua lapisan
BatchNorm dilatih dengan statistik batch kecil ini. Saat inferensi, setiap piksel diberi kelas dengan peluang softmax
tertinggi, tanpa ambang keyakinan, augmentasi saat uji, atau pascapemrosesan.

Model dibandingkan dalam lima skenario pengujian, masing-masing dengan citra, seed, dan pengaturan yang sama untuk semua
model: (i) perbandingan utama pada {{T6.n_images.pixel_fraction_test|int}} citra uji (Bagian 4.1); (ii) perbandingan per
kelas dan analisis kekeliruan (Bagian 4.2); (iii) perbandingan kontrol yang memisahkan head dan encoder (Bagian 4.3); (iv)
efisiensi komputasi di GPU dan CPU (Bagian 4.4); dan (v) pemeriksaan eksploratif terhadap citra hampir-duplikat, resolusi
citra, dan konfigurasi ASPP (Bagian 4.5).

@table setup: Perangkat keras, perangkat lunak, dan konfigurasi pelatihan (identik untuk M1, M2, dan M3).

# 4. HASIL DAN PEMBAHASAN

## 4.1 Perbandingan Utama

Tabel {tab:main} menyajikan hasil uji. M2 mencapai mIoU tertinggi, {{T1.M2.miou_mean|pct2}} ± {{T1.M2.miou_sd|pct2}}%,
diikuti kontrol M3 dengan {{T1.M3.miou_mean|pct2}} ± {{T1.M3.miou_sd|pct2}}% dan M1 dengan
{{T1.M1.miou_mean|pct2}} ± {{T1.M1.miou_sd|pct2}}%. Urutan yang sama berlaku untuk presisi, recall, F1 (mDice), dan
akurasi piksel, dan simpangan baku mIoU antar-seed sekitar satu poin untuk setiap model. mIoU uji lebih rendah
{{X.M1.val_minus_test|pct1}}, {{X.M2.val_minus_test|pct1}}, dan {{X.M3.val_minus_test|pct1}} poin daripada mIoU validasi
terbaik untuk M1, M2, dan M3, dengan urutan model yang sama pada kedua himpunan. Kenaikan M2 lebih besar pada recall
({{P.M1.recall_mean|pct2}}% menjadi {{P.M2.recall_mean|pct2}}%) daripada pada presisi ({{P.M1.precision_mean|pct2}}%
menjadi {{P.M2.precision_mean|pct2}}%), sehingga keunggulannya terutama karena lebih sedikit piksel tiap kelas yang
terlewat. Kurva pelatihan pada Gambar
{fig:curves} menunjukkan bahwa semua run telah mendatar: pada setiap run, mIoU validasi terbaik naik paling banyak
{{E.convergence.max_gain|pct2}} poin selama {{E.convergence.window|int}} epoch terakhir; early stopping menghentikan {{T0.M1.early_stopped|int}},
{{T0.M2.early_stopped|int}}, dan {{T0.M3.early_stopped|int}} dari tiga run M1, M2, dan M3.

@table main: Hasil uji pada FloodNet ({{T6.n_images.pixel_fraction_test|int}} citra, {{C.classes.num_classes|int}}
kelas; rerata ± sd atas tiga seed; CI = bootstrap berpasangan 95%; presisi, recall, dan F1 adalah rerata makro). Model
terbaik disorot.

@fig curves G5 full: Loss latih, loss validasi, dan mIoU validasi per epoch untuk setiap run; penanda menunjukkan
epoch terpilih (mIoU validasi terbaik).

Uji statistik pada Tabel {tab:stats} menunjukkan bahwa selisih tersebut kecil kemungkinannya muncul hanya karena
citra uji yang kebetulan terpilih. M2 lebih baik daripada M1
sebesar {{T3.M2-M1.miou_diff|spct2}} poin (CI 95% {{T3.M2-M1.ci_low|spct2}} hingga {{T3.M2-M1.ci_high|spct2}}) dan
memiliki mIoU lebih tinggi pada {{T3.M2-M1.wins_b|int}} dari {{T6.n_images.pixel_fraction_test|int}} citra uji,
berbanding {{T3.M2-M1.wins_a|int}} citra yang lebih baik untuk M1 (p Holm {{T3.M2-M1.p_holm|p}},
r = {{T3.M2-M1.rank_biserial|f2}}). Dengan demikian H1, yang memprediksi DeepLabV3+ dengan ResNet-50 setara atau lebih
baik daripada U-Net dengan ResNet-34, didukung. Bila variasi antar-seed juga diambil ulang (post hoc, Bagian 4.3), CI M2 − M1
melebar menjadi {{E.hierarchical.M2-M1.ci_low|spct2}} hingga {{E.hierarchical.M2-M1.ci_high|spct2}} poin tetapi tetap
tidak memuat nol.

@table stats: Perbandingan berpasangan pada citra uji. Δ mIoU dan CI-nya (bootstrap berpasangan 95%) mengacu pada mIoU
gabungan di Tabel {tab:main}; menang/kalah/seri, p (uji peringkat bertanda Wilcoxon, koreksi Holm atas tiga
perbandingan), dan r mengacu pada mIoU per citra yang dirata-rata atas seed. Selisih dihitung dari nilai yang belum dibulatkan dan
dapat berbeda 0,01 dari selisih angka bulat di Tabel {tab:main}.

## 4.2 Kinerja per Kelas dan Kekeliruan

Tabel {tab:perclass} dan Gambar {fig:classiou} merinci hasil per kelas. Keunggulan M2 atas M1 terbesar ada pada
Background ({{T2.Background.M2_minus_M1_diff|spct1}} poin), diikuti Road Flooded
({{T2.Road Flooded.M2_minus_M1_diff|spct1}}) dan Water ({{T2.Water.M2_minus_M1_diff|spct1}}). Vehicle sedikit membaik
({{T2.Vehicle.M2_minus_M1_diff|spct1}}), sedangkan U-Net sedikit lebih baik pada Pool
({{T2.Pool.M2_minus_M1_diff|spct1}}). Untuk kelas lain yang jelas batasnya, yaitu Building Flooded, Building Non-Flooded,
Road Non-Flooded, Tree, dan Grass, ketiga model berbeda kurang dari dua poin. Dengan demikian H3, yang menduga U-Net
lebih baik pada objek kecil berkat skip connection multi-skala, hanya didukung sebagian: keunggulan itu muncul pada
Pool tetapi tidak pada Vehicle, dan kedua selisihnya kecil. Dengan encoder yang sama (M3 − M1), Pool kembali memihak
U-Net ({{T2.Pool.M3_minus_M1_diff|spct1}} poin, CI 95% {{T2.Pool.M3_minus_M1_ci_low|spct1}} hingga
{{T2.Pool.M3_minus_M1_ci_high|spct1}}) dan Vehicle tidak menunjukkan perbedaan yang jelas
({{T2.Vehicle.M3_minus_M1_diff|spct1}}, CI {{T2.Vehicle.M3_minus_M1_ci_low|spct1}} hingga
{{T2.Vehicle.M3_minus_M1_ci_high|spct1}}).

@table perclass: IoU uji per kelas (rerata tiga seed), porsi piksel uji, dan selisih M2 − M1 serta M3 − M1 beserta CI
bootstrap berpasangan 95% (deskriptif, tanpa koreksi perbandingan berganda). Model terbaik per kelas dicetak tebal.

@fig classiou G3 full: IoU uji per kelas untuk ketiga model (rerata tiga seed ± sd).

Tabel {tab:prf} memisahkan kedua jenis galat. Pada Road Flooded, keunggulan M2 berasal dari recall
({{P.M1.Road Flooded.recall|pct1}}% menjadi {{P.M2.Road Flooded.recall|pct1}}%), sedangkan presisinya hampir tidak berubah
({{P.M1.Road Flooded.precision|pct1}}% dibanding {{P.M2.Road Flooded.precision|pct1}}%): M1 melewatkan piksel jalan tergenang
yang ditemukan kedua model DeepLabV3+. Vehicle memperlihatkan pola sebaliknya pada setiap model, dengan recall sekitar
{{P.M3.Vehicle.recall|pct0}}% tetapi presisi hanya {{P.M1.Vehicle.precision|pct0}}–{{P.M2.Vehicle.precision|pct0}}%, sehingga
model menemukan sebagian besar piksel kendaraan tetapi juga melabeli piksel lain sebagai kendaraan. Background rendah pada
kedua ukuran untuk semua model, dan M1 hanya menemukan {{P.M1.Background.recall|pct1}}% pikselnya.

@table prf: Presisi (P), recall (R), dan F1 uji per kelas dalam persen untuk ketiga model (rerata tiga seed).

Confusion matrix pada Gambar {fig:confusion} memperlihatkan asal selisih pada Background. M1 memprediksi
{{T2b.M1.Background.Water|pct0}}% piksel Background sebagai Water dan {{T2b.M1.Background.Grass|pct0}}% sebagai Grass,
dibanding {{T2b.M2.Background.Water|pct0}}% dan {{T2b.M2.Background.Grass|pct0}}% untuk M2. Sebagian wilayah berlabel
Background tampak seperti air banjir, sehingga sebagian prediksi Water kemungkinan berasal dari derau label. Namun derau
label tidak menjelaskan prediksi Grass, dan karena label Background tidak diaudit, porsi rendahnya IoU Background M1
({{T2.Background.M1_iou_mean|pct1}}%) yang disebabkan derau label tidak diketahui. M1 juga
memprediksi {{T2b.M1.Road Flooded.Water|pct0}}% piksel jalan tergenang sebagai Water. Kebocoran antara kelompok tergenang
dan tidak tergenang kecil untuk semua model: {{L.M1.f2n|pct1}}% piksel tergenang diprediksi tidak tergenang oleh M1,
{{L.M2.f2n|pct1}}% oleh M2, dan {{L.M3.f2n|pct1}}% oleh M3. Dengan Background, Road Flooded, Vehicle, dan Pool sebagai
empat kelas tersulit, H4 didukung sebagian: Building Flooded tidak termasuk kelas tersulit.

@fig confusion G4 full: Confusion matrix uji yang dinormalisasi per baris untuk M1, M2, dan M3 (jumlah piksel atas
ketiga seed).

## 4.3 Head DeepLabV3+ versus Kedalaman Encoder

Model kontrol memisahkan dua komponen selisih utama (Tabel {tab:stats}). Mengganti decoder U-Net dengan head
DeepLabV3+ sambil mempertahankan ResNet-34 (M3 − M1) menaikkan mIoU sebesar {{T3.M3-M1.miou_diff|spct2}} poin (CI 95%
{{T3.M3-M1.ci_low|spct2}} hingga {{T3.M3-M1.ci_high|spct2}}; r = {{T3.M3-M1.rank_biserial|f2}}). Mengganti ResNet-34
dengan ResNet-50 pada head DeepLabV3+ yang sama (M2 − M3) menambah {{T3.M2-M3.miou_diff|spct2}} poin (CI 95%
{{T3.M2-M3.ci_low|spct2}} hingga {{T3.M2-M3.ci_high|spct2}}; r = {{T3.M2-M3.rank_biserial|f2}}). Atas citra uji, kedua
efek signifikan setelah koreksi Holm; pada jalur ini head menyumbang sekitar {{X.decoder_share|pct0}}% dari selisih
total (CI 95% {{E.hierarchical.decoder_share_image_only.ci_low|pct0}}% hingga
{{E.hierarchical.decoder_share_image_only.ci_high|pct0}}% atas citra uji; {{E.hierarchical.decoder_share.ci_low|pct0}}% hingga
{{E.hierarchical.decoder_share.ci_high|pct0}}% bila seed juga diambil ulang) dan encoder sekitar {{X.encoder_share|pct0}}%. H2, yang
menyatakan bahwa selisih decoder lebih kecil daripada selisih penuh M1–M2, didukung menurut aturan yang telah
ditetapkan; namun karena efek head positif, H2 setara dengan efek encoder yang positif dan tidak menambah informasi di
luar perbandingan M2 − M3.

Tiga analisis eksploratif, yang dilakukan setelah hasil uji terlihat, memberi catatan pada gambaran ini. Pertama, bila
tiga seed tiap model diambil ulang bersama citra uji (bootstrap hierarkis), efek head tetap jelas positif (CI 95%
{{E.hierarchical.M3-M1.ci_low|spct2}} hingga {{E.hierarchical.M3-M1.ci_high|spct2}} poin), tetapi efek encoder tidak
({{E.hierarchical.M2-M3.ci_low|spct2}} hingga {{E.hierarchical.M2-M3.ci_high|spct2}}), sehingga dengan tiga seed
keunggulan encoder belum dapat dipisahkan dari variasi pelatihan. Kedua, keunggulan head per citra bergantung pada
aturan kelas per citra. Bila mIoU per citra dibatasi pada kelas yang ada di label, M2 − M1 dan M2 − M3 tetap signifikan
(keduanya p Holm {{E.gt_only.tests.M2-M1.p_holm|p}}), tetapi M3 − M1 tidak
(p {{E.gt_only.tests.M3-M1.p_holm|p}}). M1 memprediksi setidaknya satu kelas yang tidak ada di citra pada rata-rata
{{E.gt_only.images_with_spurious_class.M1|f0}} citra uji, dibanding {{E.gt_only.images_with_spurious_class.M3|f0}} untuk
M3, sehingga pada citra pada umumnya head terutama membantu dengan menghindari kelas palsu semacam itu.

Ketiga, mengeluarkan kelas Background yang bising menyisakan sembilan kelas. Pada sembilan kelas sisanya, mIoU adalah {{X.M1.miou9|pct2}}%, {{X.M2.miou9|pct2}}%, dan
{{X.M3.miou9|pct2}}% untuk M1, M2, dan M3, sehingga selisih M2 − M1 menyusut dari {{T3.M2-M1.miou_diff|pct2}} menjadi
{{X.diff9.M2-M1|pct2}} poin (CI 95% {{E.no_bg.pooled.M2-M1.ci_low|spct2}} hingga {{E.no_bg.pooled.M2-M1.ci_high|spct2}})
dan efek head dari {{T3.M3-M1.miou_diff|pct2}} menjadi {{X.diff9.M3-M1|pct2}} poin (CI
{{E.no_bg.pooled.M3-M1.ci_low|spct2}} hingga {{E.no_bg.pooled.M3-M1.ci_high|spct2}}). Ketiga perbandingan per citra tetap
signifikan tanpa Background (semua p Holm {{E.no_bg.tests.M2-M3.p_holm|p}}). DeepLabV3+ tetap lebih baik
tanpa Background, terutama melalui Water (efek head {{T2.Water.M3_minus_M1_diff|spct1}} poin, CI 95%
{{T2.Water.M3_minus_M1_ci_low|spct1}} hingga {{T2.Water.M3_minus_M1_ci_high|spct1}}) dan, dengan kepastian lebih rendah,
Road Flooded ({{T2.Road Flooded.M3_minus_M1_diff|spct1}}, CI {{T2.Road Flooded.M3_minus_M1_ci_low|spct1}} hingga
{{T2.Road Flooded.M3_minus_M1_ci_high|spct1}}), tetapi lebih dari separuh keunggulan utamanya terkait dengan Background:
mengeluarkan kelas ini memperkecil selisih M2 − M1 sebesar {{X.bg_share_of_gain|pct0}}%.

## 4.4 Efisiensi Komputasi

Tabel {tab:efficiency} dan Gambar {fig:latency} membandingkan biaya model. Dibanding M1, M2 memiliki
{{X.ratio_M2_M1.parameters_million|x2}} parameter dan {{X.ratio_M2_M1.gflops|x2}} GFLOPs, serta
{{X.ratio_M2_M1.accel_ms_median|x2}} lebih lambat di GPU dan {{X.ratio_M2_M1.cpu_ms_median|x2}} lebih lambat di CPU,
sehingga H5 didukung. Biaya relatif terbesar muncul di CPU, yang penting untuk penerapan di perangkat tepi: di sana M2
memproses {{X.M2.fps_cpu|f1}} citra per detik, dibanding {{X.M1.fps_cpu|f1}} untuk M1 dan {{X.M3.fps_cpu|f1}} untuk M3. Kontrol M3
adalah model tercepat di GPU ({{T4.M3.accel_ms_median|f1}} ms, sekitar {{X.M3.fps_accel|f0}} citra per detik) walaupun
GFLOPs-nya hampir sama dengan M1 ({{T4.M3.gflops|f1}} berbanding {{T4.M1.gflops|f1}}). Profil eksploratif (bobot acak,
batch 1, presisi campuran) menunjukkan bahwa kesamaan total itu kebetulan. Encoder berdilatasi pada M3 membutuhkan
{{E.latency.M3.gflops_encoder|f0}} GFLOPs dibanding {{E.latency.M1.gflops_encoder|f0}} untuk encoder M1 dan memerlukan
{{E.latency.M3.encoder_ms|f1}} dibanding {{E.latency.M1.encoder_ms|f1}} ms, sedangkan head DeepLabV3+ hanya
membutuhkan {{E.latency.M3.gflops_decoder|f0}} GFLOPs dibanding {{E.latency.M1.gflops_decoder|f0}} untuk decoder U-Net.
Decoder U-Net memakan {{E.latency.M1.decoder_share|pct0}}% waktu inferensi M1 tetapi hanya
{{E.latency.M1.gflops_decoder_share|pct0}}% GFLOPs-nya; karena tahap akhirnya menjalankan konvolusi sempit pada setengah
dan seluruh resolusi, hal ini konsisten dengan eksekusi yang dibatasi memori, walaupun penghitung perangkat keras tidak
diukur. Dalam penelitian ini, M3 memberikan keseimbangan akurasi dan
kecepatan terbaik, sedangkan M2 paling akurat.

@table efficiency: Biaya model (input {{C.base.preprocess.cache_width|f0}} × {{C.base.preprocess.cache_height|f0}},
batch 1; latensi median komputasi maju, tidak termasuk pemuatan model dan pembacaan citra; GPU dengan presisi campuran,
CPU dengan presisi tunggal; FPS = 1.000 / latensi; waktu latih rerata ± sd atas tiga
seed). Model tercepat disorot.

@fig latency G7 full: mIoU uji (rerata ± sd atas seed) terhadap latensi median GPU dan CPU.

## 4.5 Analisis Sensitivitas Eksploratif

Tiga pemeriksaan tambahan, juga dilakukan setelah hasil uji terlihat dan tidak dipakai untuk memilih model atau pengaturan apa pun, menyangkut data dan
konfigurasi. Hampir-duplikat: mengeluarkan {{E.leakage.thresholds.t1.n_removed|int}}
({{E.leakage.thresholds.t2.n_removed|int}}) citra uji yang memiliki pasangan hampir-duplikat di data latih membuat
M2 − M1 tetap {{E.leakage.thresholds.t1.pooled.M2-M1.diff|spct2}} ({{E.leakage.thresholds.t2.pooled.M2-M1.diff|spct2}})
poin dengan r = {{E.leakage.thresholds.t1.tests.M2-M1.rank_biserial|f2}} ({{E.leakage.thresholds.t2.tests.M2-M1.rank_biserial|f2}}), dan ketiga perbandingan terkoreksi Holm tetap
signifikan. Citra uji yang memiliki frame tetangga di data latih tidak mendapat skor lebih tinggi: rerata mIoU per
citranya lebih rendah daripada citra lain untuk setiap model (M2: {{E.leakage.mean_image_miou_adjacent.M2|pct1}}%
dibanding {{E.leakage.mean_image_miou_not_adjacent.M2|pct1}}%). Pada {{E.leakage.not_adjacent.n_kept|int}} citra uji
tanpa tetangga semacam itu, perbandingan per citra mempertahankan arah dan signifikansinya, tetapi selisih gabungan
menyusut (M2 − M1 {{E.leakage.not_adjacent.pooled.M2-M1.diff|spct2}} poin) dan selang bootstrap-nya memuat nol.

Resolusi asli: menilai ulang prediksi tersimpan terhadap mask asli (upsampling tetangga terdekat) mengubah mIoU paling
banyak {{E.native.max_abs_miou_change|pct2}} poin ({{E.native.miou_native.M1|pct2}}%, {{E.native.miou_native.M2|pct2}}%,
dan {{E.native.miou_native.M3|pct2}}% untuk M1, M2, dan M3), dan selisih berpasangan nyaris tidak berubah (M2 − M1
{{E.native.pooled.M2-M1.diff|spct2}}, M3 − M1 {{E.native.pooled.M3-M1.diff|spct2}}, M2 − M3
{{E.native.pooled.M2-M3.diff|spct2}} poin). Pengecilan ukuran mempertahankan {{E.native.gt_pixel_agreement|pct1}}% piksel
label; IoU antara mask asli dan mask yang dikembalikan setidaknya {{E.native.gt_iou_others_min|pct0}}% untuk sebagian
besar kelas, {{E.native.gt_iou.Pool|pct0}}% untuk Pool, dan {{E.native.gt_iou.Vehicle|pct0}}% untuk Vehicle.

Cabang ASPP yang tidak aktif: menolkan tap luar-pusat yang tidak terlatih pada cabang laju terbesar, sehingga cabang itu
bekerja seperti saat pelatihan, menaikkan mIoU validasi sebesar {{E.aspp_zeroed_val.M2.gain_min|pct2}} hingga
{{E.aspp_zeroed_val.M2.gain_max|pct2}} poin untuk M2 dan {{E.aspp_zeroed_val.M3.gain_min|pct2}} hingga
{{E.aspp_zeroed_val.M3.gain_max|pct2}} poin untuk M3. Konfigurasi ini karenanya sedikit merugikan DeepLabV3+, sehingga
efek head bersifat konservatif, dan sedikit lebih merugikan M3 daripada M2, sehingga efek encoder mungkin terlalu besar
sekitar {{E.aspp_zeroed_val.encoder_bias|pct1}} poin (diperkirakan pada data validasi).

## 4.6 Hasil Kualitatif dan Kasus Gagal

Gambar {fig:examples} memperlihatkan prediksi untuk citra uji yang dipilih otomatis secara merata menurut peringkat
mIoU per citra. Pada contoh ini, semua model menangkap tata letak umum bangunan, jalan, pohon, dan air, dan
citra pada peringkat atas hampir seluruhnya berhasil disegmentasi. Perbedaannya terpusat pada batas air, jalan tergenang, dan objek kecil. Gambar {fig:failures} memperlihatkan lima citra uji dengan skor terendah
untuk M2. Pemeriksaan semua kasus gagal pada citra utuh {{C.base.preprocess.cache_width|f0}} ×
{{C.base.preprocess.cache_height|f0}} dengan tumpangan label menunjukkan penyebab yang berulang: semak rapat yang dilabeli
Grass tetapi diprediksi Tree karena FloodNet tidak memiliki kelas semak; tanah gelap berlumpur yang diprediksi Water; air
banjir yang dilabeli Background; dan satu citra yang hampir seluruhnya dilabeli Water padahal sebagian adalah halaman
rumput, dengan pantulan matahari di permukaan air yang juga diprediksi Background. Beberapa galat ini merupakan masalah
anotasi, bukan galat model, sejalan dengan laporan bahwa label piksel penginderaan jauh pasti mengandung derau di batas
antarkelas [@noisyann2025].

@fig examples G6 full: Contoh prediksi uji (seed 42) dari M1, M2, dan M3 beserta mIoU per citra. Citra dan label dari
FloodNet [@rahnemoonfar].

@fig failures G8_M2 full: Lima citra uji (dari FloodNet [@rahnemoonfar]) dengan mIoU terendah untuk M2 (seed 42), beserta mIoU per citra dan reratanya
atas seed.

## 4.7 Pembahasan dan Perbandingan dengan Literatur

Tabel {tab:literature} menempatkan hasil penelitian ini di samping angka FloodNet yang telah dipublikasikan.
Perbandingan langsung tidak dimungkinkan: studi-studi tersebut memakai sembilan atau sepuluh kelas, pembagian data
sendiri atau resmi, citra validasi atau uji, dan ukuran input dari 224 × 224 hingga 713 × 713 piksel, dan tidak satu pun
dari studi di tabel tersebut yang teks lengkapnya kami baca melaporkan lebih dari satu kali pelatihan. Skor sepuluh kelas kami pada data uji resmi dengan
{{C.base.preprocess.cache_width|f0}} × {{C.base.preprocess.cache_height|f0}} piksel lebih rendah daripada beberapa
skor validasi yang dilaporkan, tetapi diukur pada himpunan terpisah yang lebih sulit dengan kelas Background yang
bising tetap disertakan. Pada himpunan kelas yang sepadan,
selisih kami ({{X.diff9.M2-M1|pct2}} poin untuk sembilan kelas seperti [@khan] dan {{T3.M2-M1.miou_diff|pct2}} poin untuk
sepuluh kelas seperti [@ic2sda2025]) jauh lebih kecil daripada ketertinggalan U-Net sekitar delapan dan tiga puluh poin
pada perbandingan satu kali pelatihan tersebut. Dengan simpangan baku antar-seed sekitar satu poin, variasi antar-run
hanya dapat menjelaskan sebagian kecil selisih itu [@akesson]; perbedaan ukuran input, pembagian data, himpunan kelas,
dan protokol pelatihan lebih mungkin menjadi penyebabnya, tetapi tidak diuji di sini.

@table literature: Hasil segmentasi FloodNet yang telah dipublikasikan dan hasil penelitian ini. Angka tidak dapat
dibandingkan langsung karena kelas, pembagian data, himpunan evaluasi, dan ukuran input berbeda; baris sembilan kelas
penelitian ini tanpa Background (eksploratif, Bagian 4.3); t/d = tidak dilaporkan.

Studi yang konfigurasinya paling dekat [@aydin2026] sejalan dengan hasil kami soal head dan berlawanan soal encoder. Dengan
ResNet-34, DeepLabV3+ mengungguli U-Net sebesar 13,88 poin di sana dan {{T3.M3-M1.miou_diff|pct2}} poin di sini. Sebagian besar
selisih yang lebih lebar itu berasal dari Vehicle dan Pool, karena U-Net pada studi tersebut mendapat IoU nol di kedua kelas
ini; bila dirata-rata atas delapan kelas lainnya, selisihnya 3,4 poin (perhitungan kami dari nilai per kelas yang
dipublikasikan). Sebaliknya, DeepLabV3+ dengan ResNet-50 lebih rendah 4,41 poin daripada dengan ResNet-34 di sana, tetapi lebih
tinggi {{T3.M2-M3.miou_diff|pct2}} poin di sini. Kedua studi berbeda dalam pembagian data, loss, pengaturan optimizer, ukuran
batch, dan ukuran input, sehingga nilainya tidak dapat dibandingkan langsung. Meski demikian, kesamaan arah pada head dan arah
yang berlawanan pada encoder konsisten dengan temuan kami bahwa efek head kokoh, sedangkan efek encoder belum dapat dipisahkan
dari variasi pelatihan.

Perbedaan dengan studi pertanian terkendali, yang tidak menemukan perbedaan signifikan antara U-Net dan DeepLabV3+
dengan encoder ResNet-34 yang sama [@controlled2026], cukup informatif. Kedua studi memakai encoder yang sama, tiga
seed, dan uji Wilcoxon, tetapi penelitian ini menguji {{T6.n_images.pixel_fraction_test|int}} pasangan citra uji,
bukan sekumpulan kecil tile, dan citra pascabanjir memuat badan air luas dengan batas yang ambigu, tempat head
DeepLabV3+ (ASPP dengan pooling tingkat citra dan skip tingkat rendah) tampaknya membantu; karena cabang atrous terbesar
tidak aktif selama pelatihan, keunggulan ini tidak dapat dikaitkan dengan piramida multi-skala secara utuh. Hasil per kelas mendukung tafsiran ini karena keunggulan terpusat pada Water, Road
Flooded, dan Background, sedangkan selisih pada objek kecil kecil dan arahnya berlawanan (Vehicle memihak DeepLabV3+
ResNet-50, Pool memihak U-Net).
Temuan ini sejalan dengan laporan bahwa DeepLabV3+ unggul pada segmentasi air dengan encoder tetap [@mahmoudnia] dan
bahwa backbone ResNet-50 merupakan pilihan kuat untuk delineasi banjir dari citra UAS [@nhres2025], sedangkan efek
encoder yang kecil sesuai dengan selisih antar-arsitektur yang tidak besar dalam pemetaan genangan [@kaushik].

Hasil ini memiliki implikasi praktis untuk citra yang serupa dengan FloodNet. M2 memiliki akurasi teramati tertinggi dan
cocok untuk analisis setelah kejadian, ketika kecepatan kurang penting. M3 cocok untuk pemrosesan yang lebih cepat di GPU
karena hanya melepas {{T3.M2-M3.miou_diff|pct2}} poin mIoU dengan latensi {{T4.M3.accel_ms_median|f1}}, bukan
{{T4.M2.accel_ms_median|f1}} ms per citra. Di CPU, semua model memerlukan lebih dari setengah detik per citra, sehingga
tidak ada yang cocok untuk pemakaian real-time di sana. Karena Road Flooded dan Vehicle masih tersegmentasi kurang
sempurna, peta hasil model sebaiknya mendukung, bukan menggantikan, keputusan manusia tentang jalan yang masih dapat
dilewati. Semua ini belum diuji dalam operasi bencana yang sebenarnya.

Penelitian ini memiliki keterbatasan. Hanya dua decoder dan dua encoder yang dibandingkan, tanpa model U-Net
ResNet-50, sehingga interaksi decoder–encoder tidak diukur dan pembagian {{X.decoder_share|pct0}}/{{X.encoder_share|pct0}}
hanya berlaku untuk jalur melalui kontrol ResNet-34. Semua model memakai satu loss dan satu set hiperparameter tanpa
penyetelan per model, batch kecil yang statistik BatchNorm-nya mungkin bising, dan laju ASPP bawaan pustaka yang
membuat cabang terbesar tidak aktif selama pelatihan; laju yang disesuaikan dengan ukuran potongan tidak diuji. Dengan
tiga seed per model, variasi antar-run diperkirakan kurang presisi, dan efek encoder tidak lebih besar daripada
sebaran antar-seed. Label resmi mengandung derau, terutama pada Background, dan tidak diaudit maupun dikoreksi.
Pembagian resmi bersifat per frame, sehingga citra uji tidak independen secara spasial dari citra latih, dan nilai
mIoU absolut sebaiknya dibaca sebagai perkiraan dalam satu kejadian. Model dilatih dan dievaluasi pada
{{C.base.preprocess.cache_width|f0}} × {{C.base.preprocess.cache_height|f0}} piksel, latensi diukur pada satu GPU
laptop, dan analisis tanpa Background serta pemeriksaan sensitivitas bersifat post hoc; pada citra uji tanpa frame
tetangga di data latih, selisih gabungan M2 − M1 lebih kecil dan CI-nya memuat nol.
Terakhir, hasil ini hanya mencakup satu kejadian banjir, dan generalisasi lintas domain masih merupakan masalah terbuka
[@aifloodsense2026].

# 5. KESIMPULAN DAN SARAN

Penelitian ini membandingkan U-Net dengan ResNet-34 (M1) dan DeepLabV3+ dengan ResNet-50 (M2) pada pembagian resmi
FloodNet dengan satu protokol terkendali, dan rumusan masalahnya dapat dijawab secara langsung. Untuk RQ1, M2 mencapai
mIoU uji {{T1.M2.miou_mean|pct2}}% dan M1 {{T1.M1.miou_mean|pct2}}%. Untuk RQ2, selisih {{T3.M2-M1.miou_diff|pct2}} poin
(CI 95% {{T3.M2-M1.ci_low|pct2}} hingga {{T3.M2-M1.ci_high|pct2}}) signifikan secara statistik atas citra uji. Untuk RQ3,
pada jalur melalui kontrol DeepLabV3+ ResNet-34 (M3), sekitar {{X.decoder_share|pct0}}% selisih berasal dari head
DeepLabV3+ dan sekitar {{X.encoder_share|pct0}}% dari encoder yang lebih dalam, efek yang dalam analisis post hoc belum
dapat dipisahkan dari variasi pelatihan dengan tiga seed. Untuk RQ4, Background, Road Flooded, Vehicle, dan Pool adalah
kelas tersulit, dan Background yang diprediksi sebagai Water merupakan kekeliruan terbesar pada semua model relatif
terhadap ukuran kelasnya. Untuk RQ5, M2 paling akurat tetapi {{X.ratio_M2_M1.accel_ms_median|x2}} lebih lambat daripada M1
di GPU, sedangkan M3 paling cepat ({{T4.M3.accel_ms_median|f1}} ms per citra) dengan mIoU {{T1.M3.miou_mean|pct2}}%.

Kesimpulan ini hanya berlaku pada dataset ini: {{T6.n_images.pixel_fraction_test|int}} citra uji dari satu kejadian banjir,
dua decoder, dua encoder, dan tiga seed per model. Besar keunggulannya juga bergantung pada kelas Background yang labelnya
bising, karena analisis post hoc tanpa kelas ini menurunkan selisih menjadi {{X.diff9.M2-M1|pct2}} poin. Dalam batas
tersebut, head DeepLabV3+ merupakan sumber peningkatan yang lebih andal daripada encoder yang lebih dalam.

Penelitian lanjutan disarankan untuk (i) melatih U-Net dengan ResNet-50 agar desain 2 × 2 lengkap, dengan lebih banyak seed
per model; (ii) menyesuaikan laju ASPP dengan ukuran potongan latih; (iii) mengaudit label Background dan mengulang
evaluasi dengan mask yang telah dikoreksi; (iv) menguji model yang telah dilatih pada dataset banjir lain untuk mengukur
generalisasi; dan (v) mengukur latensi pada perangkat keras UAV tertanam.

#! UCAPAN TERIMA KASIH

Penulis berterima kasih kepada pembuat dataset FloodNet yang telah menyediakan citra dan anotasinya secara terbuka.
Penelitian ini tidak menerima pendanaan eksternal. Penulis memakai Claude Code (Anthropic), asisten pemrograman berbasis
AI generatif, untuk menulis dan memperbaiki kode pelatihan dan analisis, menyusun dan menyunting naskah, serta memeriksa
metadata rujukan. Penulis telah meninjau dan memverifikasi seluruh kode, hasil, dan teks serta bertanggung jawab penuh
atas isinya.

#! KONFLIK KEPENTINGAN

Penulis menyatakan tidak ada konflik kepentingan.

#! PERNYATAAN ETIKA

Penelitian ini hanya memakai dataset citra udara yang telah dirilis untuk publik. Penelitian tidak melibatkan partisipan
manusia maupun hewan, dan tidak ada data pribadi baru yang dikumpulkan; karena itu persetujuan etik dan persetujuan subjek
tidak diperlukan.

#! PERNYATAAN KETERSEDIAAN DATA

Dataset FloodNet-Supervised v1.0 [@rahnemoonfar] tersedia di https://github.com/BinaLab/FloodNet-Supervised_v1.0.
Kode, berkas konfigurasi, hasil per run, dan skrip yang menghasilkan setiap tabel dan gambar dalam naskah ini berada di
repositori https://github.com/Fmusaaa/FloodNet-Segmentation. Repositori bersifat privat selama penelaahan; akses diberikan
penulis atas permintaan, dan repositori akan dibuka untuk publik saat naskah diterbitkan. Riwayat repositori, termasuk commit yang menetapkan hipotesis (585d596) dan aturan keputusannya
(e3c0fd1), dapat dibagikan kepada penelaah atas permintaan.

#! DAFTAR PUSTAKA
