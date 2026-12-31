# Cek Referensi (dibangun otomatis oleh `scripts/verify_references.py`, jangan diedit manual)

## Aturan template AICT (PRD §14)

| Aturan | Nilai | Lulus |
|---|---|---|
| Jumlah entri ≥ 50 | 75 | ya |
| Artikel jurnal ≥ 70% | 63/75 = 84% | ya |
| Jurnal 2023–2026 ≥ 70% (dari semua entri) | 55/75 = 73% | ya |
| Sitasi diri ≤ 15% | 0/75 = 0% (daftar nama penulis kosong) | ya |

## Masalah

- Tidak ada.

## Daftar rujukan

| # | Kunci | Jenis | Tahun | Bagian | Klaim yang dirujuk | Cara cek |
|---|---|---|---|---|---|---|
| 1 | adikari | journal-article | 2026 | 1 | Tinjauan computer vision untuk banjir bandang: segmentasi berbasis CNN paling praktis untuk ekstraksi genangan | abstrak |
| 2 | hernandez | journal-article | 2022 | 1 | UAV di skenario banjir butuh AI di tepi (edge) karena infrastruktur cloud sering tidak tersedia; PSPNet, DeepLabV3, U-Net × ResNet-152/EfficientNet/MobileNet di FloodNet 10 kelas (398 citra berlabel + pseudo-label), inferensi di Jetson | teks lengkap (MDPI, 31 Des 2026) |
| 3 | misra | journal-article | 2025 | 1 | Model deep learning Sentinel-1 memetakan banjir global 10 tahun; pemantauan banjir efektif itu penting | abstrak |
| 4 | munawar | journal-article | 2021 | 1 | UAV dan citra udara + CNN untuk deteksi banjir dan penilaian kerusakan dalam manajemen bencana | abstrak |
| 5 | nearing | journal-article | 2024 | 1 | AI memprediksi banjir ekstrem di DAS tanpa stasiun ukur; banjir bencana paling umum dan berdampak besar di negara berkembang | abstrak |
| 6 | reichstein | journal-article | 2025 | 1 | Perspektif: AI terintegrasi untuk sistem peringatan dini risiko iklim dan multi-bahaya | abstrak |
| 7 | silwal | journal-article | 2026 | 1 | Tinjauan ML/DL untuk pemetaan genangan banjir sebagai alternatif model hidrodinamika yang mahal komputasi | abstrak |
| 8 | tao | journal-article | 2024 | 1 | Tinjauan sensor pemantauan banjir: dari sensor darat ke wahana udara/penginderaan jauh resolusi tinggi | abstrak |
| 9 | zhangm | journal-article | 2025 | 1 | Tinjauan kritis penginderaan jauh optik dan ML untuk pemetaan kerusakan banjir; citra bebas awan sulit didapat saat banjir | abstrak |
| 10 | aifloodsense2026 | journal-article | 2026 | 2.1 | AIFloodSense: 470 citra udara dari 230 kejadian banjir di 64 negara; generalisasi lintas domain masih terbatas | abstrak |
| 11 | aini | journal-article | 2026 | 2.1 | U-Net vs Attention U-Net untuk segmentasi banjir biner dari citra UAV (290 citra, 256×256) | abstrak |
| 12 | andrew | journal-article | 2023 | 2.1 | U-Net, PSPNet, DeepLabV3 dengan backbone ResNet untuk klasifikasi banjir SAR | abstrak |
| 13 | chandio | journal-article | 2025 | 2.1 | DeepLabV3 + ResNet-50 untuk segmentasi area banjir, dibandingkan dengan backbone lain | abstrak |
| 14 | charandabi | journal-article | 2026 | 2.1 | TMSA-Net: U-Net + transformer multi-skala untuk segmentasi banjir dengan latar ramai dan puing | abstrak |
| 15 | debris2025 | journal-article | 2025 | 2.1 | Citra udara pasca-Hurricane Helene untuk estimasi puing di darat dan air memakai segmentasi | abstrak |
| 16 | fawakherji | journal-article | 2025 | 2.1 | DeepFlood: dataset citra udara + SAR dengan label vegetasi tergenang, salah satu area tersulit | abstrak |
| 17 | floodclass2023 | journal-article | 2023 | 2.1 | 11 model CNN untuk klasifikasi citra FloodNet (tergenang vs tidak), bukan segmentasi | abstrak |
| 18 | floodlens2026 | proceedings-article | 2026 | 2.1 | UNet++ (ResNet34/EfficientNet-B4) semi-supervised di FloodNet 10 kelas; mIoU validasi 0,77; ResNet34 lebih cepat 3 ms | abstrak |
| 19 | ic2sda2025 | proceedings-article | 2025 | 2.1 | U-Net dan DeepLabV3+ sama-sama ResNet-50 di FloodNet 10 kelas, 256×256, CE, AdamW, ±60 epoch, satu run; hanya angka val: mIoU U-Net 0,377 vs DeepLabV3+ 0,678; recall Vehicle 3% vs 37,6%; tanpa angka test, seed ganda, atau uji statistik | teks lengkap (PDF dari penulis) |
| 20 | icrai2023 | proceedings-article | 2023 | 2.1 | Perbandingan UNet, SegNet, PSPNet, DeepLabV3+ dan SegFormer di RescueNet & FloodNet; SegFormer terbaik, mIoU 82,22% di FloodNet | abstrak |
| 21 | ingarss2025 | proceedings-article | 2025 | 2.1 | U-Net dengan hiperparameter dioptimasi metaheuristik (GOA) di FloodNet; model sering melewatkan objek kecil dan keliru tergenang vs tidak | abstrak |
| 22 | karci | journal-article | 2026 | 2.1 | Perbandingan UNet, SegNet, DeepLabV3+ dengan backbone EfficientNet/ResNet untuk segmentasi banjir; UNet-EfficientNet terbaik (IoU 0,927) | abstrak |
| 23 | kaushik | journal-article | 2026 | 2.1 | Model fondasi geospasial vs U-Net/DeepLabv3+ untuk pemetaan genangan; selisih antar model hanya 2–5% | abstrak |
| 24 | khan | journal-article | 2023 | 2.1 | Model U-shape multi-skala di FloodNet (9 kelas, split 70/30 sendiri, crop 512, CE+Dice); U-Net 50,84, DeepLabV3+ 58,61, PSPNet 80,35, usulan 84,72 mIoU | teks lengkap (ringkasan halaman, angka perlu dicek ke PDF) |
| 25 | lgrsfloodnet2025 | journal-article | 2025 | 2.1 | Jaringan fusi SAR-DEM yang juga dinamai 'FloodNet' (bukan dataset FloodNet) — dicatat untuk menghindari kerancuan nama | abstrak |
| 26 | mahmoudnia | journal-article | 2026 | 2.1 | U-Net, U-Net++, DeepLabV3+, FPN dengan encoder ResNet-34 yang sama dan protokol identik untuk segmentasi badan air; DeepLabV3+ tertinggi (IoU 0,955) | abstrak |
| 27 | moghimi | journal-article | 2024 | 2.1 | SAM, U-Net, DeepLabV3+, LinkNet, PSPNet, PAN (ResNet50) untuk segmentasi air sungai; air sulit karena pantulan langit dan warna beragam | abstrak |
| 28 | nhres2025 | journal-article | 2025 | 2.1 | DeepLabV3+ untuk delineasi banjir dari citra UAS; ResNet-50 backbone terbaik dibanding ResNet-18, MobileNetV2, Xception | abstrak |
| 29 | polushko | journal-article | 2024 | 2.1 | BlessemFlood21: dataset RGB drone resolusi tinggi bergeoreferensi untuk segmentasi air banjir sungai | abstrak |
| 30 | preetha | journal-article | 2026 | 2.1 | Swin Transformer + decoder ringan di FloodNet 10 kelas; mIoU validasi 84,1% pada 224×224 dengan DenseCRF dan TTA; uji Wilcoxon + paired t-test per citra di validasi (N = 450); angka baseline diambil dari paper lain | teks lengkap (Scientific Reports, 31 Des 2026) |
| 31 | rahnemoonfar | journal-article | 2021 | 2.1 | Dataset FloodNet (Harvey, UAV 4000×3000); baseline segmentasi ENet/DeepLabV3+/PSPNet di test: mIoU 42,61/61,53/79,69 (9 kelas, input 713×713); kendaraan & kolam paling sulit, lalu bangunan/jalan tergenang | teks lengkap (arXiv/ar5iv) |
| 32 | rescuenet | journal-article | 2023 | 2.1 | RescueNet: dataset UAV pascabencana (Hurricane Michael) beranotasi piksel semua kelas; pelengkap FloodNet | abstrak |
| 33 | semisupdamage2023 | journal-article | 2023 | 2.1 | Transformer semi-supervised pada citra udara ultra-resolusi untuk prediksi tingkat kerusakan bangunan multikelas | abstrak |
| 34 | shaheen | journal-article | 2025 | 2.1 | SwinSegFormer di FloodNet: mIoU validasi 75,1%; fokus kelas sulit kendaraan, kolam, jalan tergenang/tidak | abstrak |
| 35 | shi | journal-article | 2025 | 2.1 | Segmentasi interaktif berbasis prompt untuk banjir perkotaan dari UAV; anotasi pascabencana mahal dan langka | abstrak |
| 36 | shokati | journal-article | 2026 | 2.1 | SAM fine-tuned vs U-Net ResNet-50/101 untuk pemetaan banjir dari citra udara; SAM prompt titik terbaik (IoU 0,90) | abstrak |
| 37 | simantiris | journal-article | 2024 | 2.1 | Segmentasi banjir tanpa supervisi pada citra UAV berbasis warna (LAB, indeks vegetasi) | abstrak |
| 38 | sui | journal-article | 2025 | 2.1 | TDBOSegNet: segmentasi objek terdampak (jalan/bangunan tergenang) dari citra banjir UAV dengan ASPP dan SAM | abstrak |
| 39 | toma | journal-article | 2024 | 2.1 | ML dan DL (U-Net, DeepLabV3, Mask R-CNN) untuk deteksi banjir Sentinel-1 di lima lokasi | abstrak |
| 40 | azad2024 | journal-article | 2024 | 2.2 | Tinjauan varian U-Net; U-Net arsitektur segmentasi paling luas dipakai berkat desain modular | abstrak |
| 41 | chen2017deeplab | journal-article | 2018 | 2.2 | Konvolusi atrous dan ASPP untuk menangkap objek dan konteks multi-skala | abstrak |
| 42 | chen2018 | proceedings-article (manual) | 2018 | 2.2 | DeepLabV3+: ASPP + decoder ringan dengan konvolusi separable | metadata (karya metode baku; isi metode diketahui umum) |
| 43 | chenm | journal-article | 2025 | 2.2 | Transfer learning hierarkis dengan transformer vs CNN untuk segmentasi tutupan lahan | abstrak |
| 44 | glia2025 | journal-article | 2025 | 2.2 | UNet-ResNet18 dengan attention global-lokal untuk segmentasi UAV real-time (72,4 fps) | abstrak |
| 45 | he2016 | proceedings-article | 2016 | 2.2 | ResNet: pembelajaran residual memudahkan pelatihan jaringan dalam (encoder ResNet-34/50) | abstrak |
| 46 | huang | journal-article | 2024 | 2.2 | Survei segmentasi semantik citra penginderaan jauh dan tantangannya | abstrak |
| 47 | lgrsdlv3 | journal-article | 2024 | 2.2 | DeepLabV3+ unggul di segmentasi aerial berkat ASPP, tetapi kehilangan informasi saat upsampling | abstrak |
| 48 | mambauav2024 | journal-article | 2024 | 2.2 | Ketimpangan kelas, objek kecil, dan batas rumit menyulitkan segmentasi UAV; Mamba-UAV-SegNet real-time | abstrak |
| 49 | ovssuav2025 | journal-article | 2025 | 2.2 | Segmentasi UAV resolusi tinggi: downsampling/cropping mengorbankan detail atau konteks global | abstrak |
| 50 | ricecomp2023 | journal-article | 2023 | 2.2 | Perbandingan jaringan segmentasi CNN vs Vision Transformer untuk identifikasi padi Sentinel-2 | abstrak |
| 51 | ronneberger | proceedings-article (manual) | 2015 | 2.2 | Arsitektur U-Net: encoder-decoder dengan skip connection | metadata (karya metode baku; isi metode diketahui umum) |
| 52 | uavseg2025 | journal-article | 2025 | 2.2 | Objek di citra UAV punya skala beragam; penggabungan fitur rendah-tinggi tanpa olahan menurunkan presisi | abstrak |
| 53 | unetensemble2024 | journal-article | 2024 | 2.2 | Ensemble U-Net dengan tiga backbone berbeda untuk segmentasi penginderaan jauh termasuk data UAV | abstrak |
| 54 | wangyan | journal-article | 2024 | 2.2 | MST-DeepLabv3+: DeepLabv3+ dengan backbone ringan dan attention untuk citra penginderaan jauh resolusi tinggi | abstrak |
| 55 | yua | journal-article | 2023 | 2.2 | Tinjauan segmentasi penginderaan jauh dengan sampel kecil; anotasi piksel mahal dan butuh keahlian | abstrak |
| 56 | akesson | journal-article | 2024 | 2.3 | Efek acak saat training (50 seed nnU-Net) membuat perbandingan model segmentasi dengan satu run tidak andal | abstrak |
| 57 | imbalancers2026 | journal-article | 2026 | 2.3 | Ketimpangan kelas dan anotasi tidak lengkap (objek tak berlabel jadi negatif) merusak pelatihan segmentasi penginderaan jauh | abstrak |
| 58 | maierhein2024 | journal-article | 2024 | 2.3 | Rekomendasi metrik validasi: IoU/Dice baku untuk segmentasi semantik kecuali struktur selalu kecil; selang kepercayaan untuk metrik | teks lengkap PMC (sebagian lewat ringkasan) |
| 59 | milletari | proceedings-article | 2016 | 2.3 | Loss Dice untuk menangani ketimpangan latar dan objek | abstrak |
| 60 | rainio | journal-article | 2024 | 2.3 | Panduan metrik evaluasi dan memilih uji statistik untuk membandingkan model ML, termasuk segmentasi | abstrak |
| 61 | reinke2024 | journal-article | 2024 | 2.3 | Katalog jebakan (pitfall) pemilihan metrik validasi analisis citra hasil konsensus Delphi | abstrak |
| 62 | terven2025 | journal-article | 2025 | 2.3 | Survei pasangan loss–metrik dan multi-loss untuk ketimpangan kelas | abstrak |
| 63 | yeung2022 | journal-article | 2022 | 2.3 | Loss segmentasi umumnya berbasis CE, Dice, atau gabungannya; ketahanannya terhadap ketimpangan kelas berbeda | abstrak |
| 64 | deng2009 | proceedings-article | 2009 | 3 | ImageNet: sumber bobot pralatih encoder | abstrak |
| 65 | holm | journal-article (manual) | 1979 | 3 | Koreksi Holm untuk perbandingan berganda | metadata (karya metode baku; isi metode diketahui umum) |
| 66 | loshchilov | proceedings-article (manual) | 2019 | 3 | Optimizer AdamW (weight decay terpisah) | metadata (karya metode baku; isi metode diketahui umum) |
| 67 | paszke | proceedings-article (manual) | 2019 | 3 | PyTorch | metadata (karya metode baku; isi metode diketahui umum) |
| 68 | smp | software (manual) | 2019 | 3 | Pustaka segmentation_models_pytorch (implementasi U-Net/DeepLabV3+) | metadata (karya metode baku; isi metode diketahui umum) |
| 69 | kerby | journal-article | 2014 | 3 | Rumus korelasi rank-biserial berpasangan r = (W+ − W−) / (W+ + W−) dari jumlah peringkat Wilcoxon | metadata (karya metode baku; rumus diketahui umum) |
| 70 | wilcoxon | journal-article (manual) | 1945 | 3 | Uji peringkat bertanda Wilcoxon untuk perbandingan berpasangan | metadata (karya metode baku; isi metode diketahui umum) |
| 71 | edgebench2026 | journal-article | 2026 | 4 | Benchmark segmentasi ringan di Jetson dengan 3 seed dan latensi FP32/FP16; contoh pelaporan akurasi-efisiensi | abstrak |
| 72 | noisyann2025 | journal-article | 2025 | 4 | Anotasi piksel penginderaan jauh mahal dan pasti mengandung derau, terutama di batas antarkelas | abstrak |
| 73 | controlled2026 | journal-article | 2026 | 2.2 | Perbandingan terkendali U-Net, DeepLabV3, DeepLabV3+ dengan encoder ResNet-34 yang sama, split tetap, 3 seed, uji Wilcoxon pada 372 tile UAV RGB pertanian Vietnam (6 kelas); di CE ketiganya setara (mIoU 0,706/0,708/0,712, semua p > 0,23); galat utama kelas minoritas terserap ke Vegetation (kelas mayoritas 55%); pembobotan kelas & focal loss menaikkan recall tetapi tidak mIoU; U-Net paling tidak stabil antar-seed saat rebalancing | abstrak (disalin penulis; teks lengkap tertutup) |
| 74 | aydin2026 | journal-article | 2026 | 2.1 | U-Net R34 54,99, DeepLabV3+ R34 68,87, DeepLabV3+ R50 64,46 mIoU di FloodNet 10 kelas, 512×512, split acak 70/15/15, batch 2, Adam, CE; IoU Vehicle & Pool U-Net = 0; tanpa seed ganda atau uji statistik | teks lengkap (PDF dari penulis naskah, Tabel 2-3 dicek 31 Des 2026) |
| 75 | wutao2026 | journal-article | 2026 | 2.1 | Transformer tahan rotasi di FloodNet, 10 kelas, split resmi (448 uji), tiga seed untuk keluarga LRFormer, baseline luar satu seed; sengaja tidak melaporkan p; U-Net tidak diuji; FLOPs & latensi dilaporkan | teks lengkap (MDPI, 31 Des 2026) |

## Format IEEE (urutan daftar, bukan urutan sitasi)

[1] H. Adikari, C. O’Leary, J. Harrington, and C. Lynch, “Computer vision in flash flood forecasting: A narrative review of applications, integration pathways, and future directions,” _Environmental Modelling & Software_, vol. 198, art. no. 106910, Mar. 2026, doi: 10.1016/j.envsoft.2026.106910.  
[2] D. Hernández, J. M. Cecilia, J.-C. Cano, and C. T. Calafate, “Flood Detection Using Real-Time Image Segmentation from Unmanned Aerial Vehicles on Edge-Computing Platform,” _Remote Sensing_, vol. 14, no. 1, art. no. 223, Jan. 2022, doi: 10.3390/rs14010223.  
[3] A. Misra, K. White, S. F. Nsutezo, W. Straka, and J. Lavista, “Mapping global floods with 10 years of satellite radar data,” _Nature Communications_, vol. 16, no. 1, art. no. 5762, Jul. 2025, doi: 10.1038/s41467-025-60973-1.  
[4] H. Munawar, F. Ullah, S. Qayyum, S. Khan, and M. Mojtahedi, “UAVs in Disaster Management: Application of Integrated Aerial Imagery and Convolutional Neural Network for Flood Detection,” _Sustainability_, vol. 13, no. 14, art. no. 7547, Jul. 2021, doi: 10.3390/su13147547.  
[5] G. Nearing et al., “Global prediction of extreme floods in ungauged watersheds,” _Nature_, vol. 627, no. 8004, pp. 559–563, Mar. 2024, doi: 10.1038/s41586-024-07145-1.  
[6] M. Reichstein et al., “Early warning of complex climate risk with integrated artificial intelligence,” _Nature Communications_, vol. 16, no. 1, art. no. 2564, Mar. 2025, doi: 10.1038/s41467-025-57640-w.  
[7] A. Silwal et al., “A Comprehensive Review of Machine Learning and Deep Learning Methods for Flood Inundation Mapping,” _Earth_, vol. 7, no. 2, art. no. 44, Mar. 2026, doi: 10.3390/earth7020044.  
[8] Y. Tao, B. Tian, B. R. Adhikari, Q. Zuo, X. Luo, and B. Di, “A Review of Cutting-Edge Sensor Technologies for Improved Flood Monitoring and Damage Assessment,” _Sensors_, vol. 24, no. 21, art. no. 7090, Nov. 2024, doi: 10.3390/s24217090.  
[9] M. Zhang et al., “Optical Remote Sensing for Global Flood Disaster Mapping: A Critical Review Towards Operational Readiness,” _Remote Sensing_, vol. 17, no. 11, art. no. 1886, May 2025, doi: 10.3390/rs17111886.  
[10] G. Simantiris, K. Bacharidis, A. Papanikolaou, P. Giannakakis, and C. Panagiotakis, “AIFloodSense: A Global Aerial Imagery Dataset for Semantic Segmentation and Understanding of Flooded Environments,” _Remote Sensing_, vol. 18, no. 6, art. no. 938, Mar. 2026, doi: 10.3390/rs18060938.  
[11] F. Aini, M. Akrom, and G. Alfa, “Comparison of U-Net and Attention U-Net for Binary Flood Segmentation from UAV Imagery,” _Journal of Applied Informatics and Computing_, vol. 10, no. 4, pp. 3132–3139, Aug. 2026, doi: 10.30871/jaic.v10i4.13263.  
[12] O. Andrew, A. Apan, D. R. Paudyal, and K. Perera, “Convolutional Neural Network-Based Deep Learning Approach for Automatic Flood Mapping Using NovaSAR-1 and Sentinel-1 Data,” _ISPRS International Journal of Geo-Information_, vol. 12, no. 5, art. no. 194, May 2023, doi: 10.3390/ijgi12050194.  
[13] A. A. Chandio, M. Leghari, Harris, and S. Umar, “Flood Area Segmentation using Semantic Segmentation-based Deep Learning Models,” _Fusion Journal of Engineering and Sciences_, Nov. 2025, doi: 10.64615/fjes...2025.68.  
[14] P. Imanzadeh Charandabi, S. Palaiahnakote, A. Antonacopoulos, and C. Clausner, “TMSA‐Net: Transformer‐Based Multi‐Scale Attention U‐Net for Flood Image Segmentation,” _CAAI Transactions on Intelligence Technology_, vol. 11, no. 4, pp. 1104–1126, Aug. 2026, doi: 10.1049/cit2.70169.  
[15] D. Aggarwal, S. Gautam, D. Whitehurst, and K. Kochersberger, “Post-Hurricane Debris and Community Flood Damage Assessment Using Aerial Imagery,” _Remote Sensing_, vol. 17, no. 18, art. no. 3171, Sep. 2025, doi: 10.3390/rs17183171.  
[16] M. Fawakherji, J. Blay, M. Anokye, L. Hashemi-Beni, and J. Dorton, “DeepFlood for Inundated Vegetation High-Resolution Dataset for Accurate Flood Mapping and Segmentation,” _Scientific Data_, vol. 12, no. 1, art. no. 271, Feb. 2025, doi: 10.1038/s41597-025-04554-3.  
[17] J. Jackson, S. B. Yussif, R. A. Patamia, K. Sarpong, and Z. Qin, “Flood or Non-Flooded: A Comparative Study of State-of-the-Art Models for Flood Image Classification Using the FloodNet Dataset with Uncertainty Offset Analysis,” _Water_, vol. 15, no. 5, art. no. 875, Feb. 2023, doi: 10.3390/w15050875.  
[18] V. Manaswini and R. K. K, “FloodLens: A Semi-Supervised Segmentation Framework for Post-Flood Assessment using UAV Imagery,” in _Proc. 2026 International Conference on Intelligent and Sustainable AI Systems (ICOSAAS)_, 2026, pp. 55–62, doi: 10.1109/icosaas68663.2026.11649384.  
[19] K. R. Anis, B. Hacene, and B. Aissa, “Flood Scene Understanding Using U-Net and DeepLabV3+: Semantic Segmentation on FloodNet,” in _Proc. 2025 International Conference on Intelligent Computer Systems, Data Science and Applications (IC2SDA)_, 2025, pp. 1–8, doi: 10.1109/ic2sda68097.2025.11331401.  
[20] M. H. Asad, M. M. Asim, M. N. M. Awan, and M. H. Yousaf, “Natural Disaster Damage Assessment using Semantic Segmentation of UAV Imagery,” in _Proc. 2023 International Conference on Robotics and Automation in Industry (ICRAI)_, 2023, pp. 1–7, doi: 10.1109/icrai57502.2023.10089539.  
[21] Y. W. Chit and J. Sreevalsan-Nair, “Hybrid Deep Learning for Semantic Segmentation of High-Resolution Aerial Imagery for Post-Flood Scene Understanding,” in _Proc. 2025 IEEE India Geoscience and Remote Sensing Symposium (InGARSS)_, 2025, pp. 326–330, doi: 10.1109/ingarss67683.2025.11583805.  
[22] Ş. Karcı, E. Özceylan Aslan, K. Yıldız, and Ö. Demir, “Deep learning based flood segmentation: evaluating EfficientNet and ResNet for UNet, SegNet and DeepLabV3+,” _Natural Hazards_, vol. 122, no. 6, art. no. 263, Mar. 2026, doi: 10.1007/s11069-026-07972-7.  
[23] S. Kaushik, L. Maurya, B. Tellman, and Z. Zhang, “Assessing Geo-Foundational Models for Flood Inundation Mapping: Benchmarking Models for Sentinel-1, Sentinel-2, and Planetscope,” _IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing_, vol. 19, pp. 5649–5665, 2026, doi: 10.1109/jstars.2026.3656855.  
[24] S. D. Khan and S. Basalamah, “Multi-Scale and Context-Aware Framework for Flood Segmentation in Post-Disaster High Resolution Aerial Images,” _Remote Sensing_, vol. 15, no. 8, art. no. 2208, Apr. 2023, doi: 10.3390/rs15082208.  
[25] Q. Ge et al., “FloodNet: A Multilevel Multimodal Fusion Network With Semantic Consistency Constraint Strategy for Flood Segmentation,” _IEEE Geoscience and Remote Sensing Letters_, vol. 22, pp. 1–5, 2025, doi: 10.1109/lgrs.2025.3610188.  
[26] A. Mahmoudnia and M. Kordmafi, “GeoAI Framework for Evaluation of Deep Learning Models in Water Body Segmentation,” _ISPRS Annals of the Photogrammetry, Remote Sensing and Spatial Information Sciences_, vol. X-4/W8-2025, pp. 465–472, May 2026, doi: 10.5194/isprs-annals-x-4-w8-2025-465-2026.  
[27] A. Moghimi, M. Welzel, T. Celik, and T. Schlurmann, “A Comparative Performance Analysis of Popular Deep Learning Models and Segment Anything Model (SAM) for River Water Segmentation in Close-Range Remote Sensing Imagery,” _IEEE Access_, vol. 12, pp. 52067–52085, 2024, doi: 10.1109/access.2024.3385425.  
[28] A. A. Sundaresan and A. A. Solomon, “Post-disaster flooded region segmentation using DeepLabv3+ and unmanned aerial system imagery,” _Natural Hazards Research_, vol. 5, no. 2, pp. 363–371, Jun. 2025, doi: 10.1016/j.nhres.2024.12.003.  
[29] V. Polushko et al., “BlessemFlood21: A High-Resolution Georeferenced Dataset for Advanced Analysis of River Flood Scenarios,” _IEEE Access_, vol. 12, pp. 176389–176405, 2024, doi: 10.1109/access.2024.3487413.  
[30] S. Preetha, S. P. M S, and P. Manikandan, “Optimized flood scene segmentation with swin transformer-based architecture,” _Scientific Reports_, vol. 16, no. 1, art. no. 20532, Mar. 2026, doi: 10.1038/s41598-026-39188-x.  
[31] M. Rahnemoonfar, T. Chowdhury, A. Sarkar, D. Varshney, M. Yari, and R. R. Murphy, “FloodNet: A High Resolution Aerial Imagery Dataset for Post Flood Scene Understanding,” _IEEE Access_, vol. 9, pp. 89644–89654, 2021, doi: 10.1109/access.2021.3090981.  
[32] M. Rahnemoonfar, T. Chowdhury, and R. Murphy, “RescueNet: A High Resolution UAV Semantic Segmentation Dataset for Natural Disaster Damage Assessment,” _Scientific Data_, vol. 10, no. 1, art. no. 913, Dec. 2023, doi: 10.1038/s41597-023-02799-4.  
[33] D. K. Singh and V. Hoskere, “Post Disaster Damage Assessment Using Ultra-High-Resolution Aerial Imagery with Semi-Supervised Transformers,” _Sensors_, vol. 23, no. 19, art. no. 8235, Oct. 2023, doi: 10.3390/s23198235.  
[34] M. T. Shaheen, H. Iqbal, N. Khurshid, H. Sadia, and N. Saeed, “SwinSegFormer: Advancing Aerial Image Semantic Segmentation for Flood Detection,” _IEEE Open Journal of the Computer Society_, vol. 6, pp. 645–657, 2025, doi: 10.1109/ojcs.2025.3565185.  
[35] L. Shi, K. Yang, Y. Chen, and G. Chen, “An Interactive Prompt Based Network for Urban Floods Area Segmentation Using UAV Images,” _IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing_, vol. 18, pp. 935–948, 2025, doi: 10.1109/jstars.2024.3498865.  
[36] H. Shokati, K. D. Seufferheld, P. Fiener, and T. Scholten, “Rapid flood mapping from aerial imagery using fine-tuned SAM and ResNet-backboned U-Net,” _Hydrology and Earth System Sciences_, vol. 30, no. 3, pp. 743–756, Feb. 2026, doi: 10.5194/hess-30-743-2026.  
[37] G. Simantiris and C. Panagiotakis, “Unsupervised Color-Based Flood Segmentation in UAV Imagery,” _Remote Sensing_, vol. 16, no. 12, art. no. 2126, Jun. 2024, doi: 10.3390/rs16122126.  
[38] Y. Sui, W. Shan, M. Wang, Y. Yang, and M. Wang, “TDBOSegNet: A Semantic Segmentation Model for Typical Disaster-Bearing Objects in UAV Images of Flood Disasters,” _Canadian Journal of Remote Sensing_, vol. 51, no. 1, art. no. 2589555, Dec. 2025, doi: 10.1080/07038992.2025.2589555.  
[39] A. Toma, I. Șandric, and B.-A. Mihai, “Flooded area detection and mapping from Sentinel-1 imagery. Complementary approaches and comparative performance evaluation,” _European Journal of Remote Sensing_, vol. 57, no. 1, art. no. 2414004, Dec. 2024, doi: 10.1080/22797254.2024.2414004.  
[40] R. Azad et al., “Medical Image Segmentation Review: The Success of U-Net,” _IEEE Transactions on Pattern Analysis and Machine Intelligence_, vol. 46, no. 12, pp. 10076–10095, Dec. 2024, doi: 10.1109/tpami.2024.3435571.  
[41] L.-C. Chen, G. Papandreou, I. Kokkinos, K. Murphy, and A. L. Yuille, “DeepLab: Semantic Image Segmentation with Deep Convolutional Nets, Atrous Convolution, and Fully Connected CRFs,” _IEEE Transactions on Pattern Analysis and Machine Intelligence_, vol. 40, no. 4, pp. 834–848, Apr. 2018, doi: 10.1109/tpami.2017.2699184.  
[42] L.-C. Chen, Y. Zhu, G. Papandreou, F. Schroff, and H. Adam, “Encoder-decoder with atrous separable convolution for semantic image segmentation,” in _Proc. European Conference on Computer Vision (ECCV)_, Munich, Germany, 2018, pp. 833–851, doi: 10.1007/978-3-030-01234-2_49.  
[43] M. Chen and L. Li, “Hierarchical Transfer Learning with Transformers to Improve Semantic Segmentation in Remote Sensing Land Use,” _Remote Sensing_, vol. 17, no. 2, art. no. 290, Jan. 2025, doi: 10.3390/rs17020290.  
[44] Z. Zhang and G. Li, “UAV Imagery Real-Time Semantic Segmentation with Global–Local Information Attention,” _Sensors_, vol. 25, no. 6, art. no. 1786, Mar. 2025, doi: 10.3390/s25061786.  
[45] K. He, X. Zhang, S. Ren, and J. Sun, “Deep Residual Learning for Image Recognition,” in _Proc. 2016 IEEE Conference on Computer Vision and Pattern Recognition (CVPR)_, 2016, pp. 770–778, doi: 10.1109/cvpr.2016.90.  
[46] L. Huang, B. Jiang, S. Lv, Y. Liu, and Y. Fu, “Deep-Learning-Based Semantic Segmentation of Remote Sensing Images: A Survey,” _IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing_, vol. 17, pp. 8370–8396, 2024, doi: 10.1109/jstars.2023.3335891.  
[47] G.-V. Nguyen and T. Huynh-The, “Enhancing Aerial Semantic Segmentation With Feature Aggregation Network for DeepLabV3+,” _IEEE Geoscience and Remote Sensing Letters_, vol. 21, pp. 1–5, 2024, doi: 10.1109/lgrs.2024.3432922.  
[48] L. Huang, J. Tan, and Z. Chen, “Mamba-UAV-SegNet: A Multi-Scale Adaptive Feature Fusion Network for Real-Time Semantic Segmentation of UAV Aerial Imagery,” _Drones_, vol. 8, no. 11, art. no. 671, Nov. 2024, doi: 10.3390/drones8110671.  
[49] Z. Chen, Y. Xie, and Y. Wei, “Toward High-Resolution UAV Imagery Open-Vocabulary Semantic Segmentation,” _Drones_, vol. 9, no. 7, art. no. 470, Jul. 2025, doi: 10.3390/drones9070470.  
[50] H. Xu, J. Song, and Y. Zhu, “Evaluation and Comparison of Semantic Segmentation Networks for Rice Identification Based on Sentinel-2 Imagery,” _Remote Sensing_, vol. 15, no. 6, art. no. 1499, Mar. 2023, doi: 10.3390/rs15061499.  
[51] O. Ronneberger, P. Fischer, and T. Brox, “U-Net: Convolutional networks for biomedical image segmentation,” in _Proc. Medical Image Computing and Computer-Assisted Intervention (MICCAI)_, Munich, Germany, 2015, pp. 234–241, doi: 10.1007/978-3-319-24574-4_28.  
[52] Z. Wang, Z.-H. You, N. Xu, C. Zhang, and D.-S. Huang, “UAVSeg: Dual-Encoder Cross-Scale Attention Network for UAV Images’ Semantic Segmentation,” _IEEE Transactions on Geoscience and Remote Sensing_, vol. 63, pp. 1–17, 2025, doi: 10.1109/tgrs.2024.3502401.  
[53] I. Dimitrovski, V. Spasev, S. Loshkovska, and I. Kitanovski, “U-Net Ensemble for Enhanced Semantic Segmentation in Remote Sensing Imagery,” _Remote Sensing_, vol. 16, no. 12, art. no. 2077, Jun. 2024, doi: 10.3390/rs16122077.  
[54] Y. Wang, L. Yang, X. Liu, and P. Yan, “An improved semantic segmentation algorithm for high-resolution remote sensing images based on DeepLabv3+,” _Scientific Reports_, vol. 14, no. 1, art. no. 9716, Apr. 2024, doi: 10.1038/s41598-024-60375-1.  
[55] A. Yu et al., “Deep Learning Methods for Semantic Segmentation in Remote Sensing with Small Data: A Survey,” _Remote Sensing_, vol. 15, no. 20, art. no. 4987, Oct. 2023, doi: 10.3390/rs15204987.  
[56] J. Åkesson, J. Töger, and E. Heiberg, “Random effects during training: Implications for deep learning-based medical image segmentation,” _Computers in Biology and Medicine_, vol. 180, art. no. 108944, Sep. 2024, doi: 10.1016/j.compbiomed.2024.108944.  
[57] Y. Regmi, S. Gautam, G. Parajuli, A. Silwal, R. Bhandari, and T. D. Acharya, “Mitigating Class Imbalance and False-Negative Supervision in Remote Sensing Semantic Segmentation Using Object-Centric Patch Sampling,” _Remote Sensing_, vol. 18, no. 16, art. no. 2844, Aug. 2026, doi: 10.3390/rs18162844.  
[58] L. Maier-Hein et al., “Metrics reloaded: recommendations for image analysis validation,” _Nature Methods_, vol. 21, no. 2, pp. 195–212, Feb. 2024, doi: 10.1038/s41592-023-02151-z.  
[59] F. Milletari, N. Navab, and S.-A. Ahmadi, “V-Net: Fully Convolutional Neural Networks for Volumetric Medical Image Segmentation,” in _Proc. 2016 Fourth International Conference on 3D Vision (3DV)_, 2016, pp. 565–571, doi: 10.1109/3dv.2016.79.  
[60] O. Rainio, J. Teuho, and R. Klén, “Evaluation metrics and statistical tests for machine learning,” _Scientific Reports_, vol. 14, no. 1, art. no. 6086, Mar. 2024, doi: 10.1038/s41598-024-56706-x.  
[61] A. Reinke et al., “Understanding metric-related pitfalls in image analysis validation,” _Nature Methods_, vol. 21, no. 2, pp. 182–194, Feb. 2024, doi: 10.1038/s41592-023-02150-0.  
[62] J. Terven, D.-M. Cordova-Esparza, J.-A. Romero-González, A. Ramírez-Pedraza, and E. A. Chávez-Urbiola, “A comprehensive survey of loss functions and metrics in deep learning,” _Artificial Intelligence Review_, vol. 58, no. 7, art. no. 195, Apr. 2025, doi: 10.1007/s10462-025-11198-7.  
[63] M. Yeung, E. Sala, C.-B. Schönlieb, and L. Rundo, “Unified Focal loss: Generalising Dice and cross entropy-based losses to handle class imbalanced medical image segmentation,” _Computerized Medical Imaging and Graphics_, vol. 95, art. no. 102026, Jan. 2022, doi: 10.1016/j.compmedimag.2021.102026.  
[64] J. Deng, W. Dong, R. Socher, L.-J. Li, Kai Li, and Li Fei-Fei, “ImageNet: A large-scale hierarchical image database,” in _Proc. 2009 IEEE Conference on Computer Vision and Pattern Recognition_, 2009, pp. 248–255, doi: 10.1109/cvpr.2009.5206848.  
[65] S. Holm, “A simple sequentially rejective multiple test procedure,” _Scandinavian Journal of Statistics_, vol. 6, no. 2, pp. 65–70, 1979. [Online]. Available: https://www.jstor.org/stable/4615733.  
[66] I. Loshchilov and F. Hutter, “Decoupled weight decay regularization,” in _Proc. International Conference on Learning Representations (ICLR)_, New Orleans, LA, USA, 2019, doi: 10.48550/arXiv.1711.05101.  
[67] A. Paszke et al., “PyTorch: An imperative style, high-performance deep learning library,” in _Proc. Advances in Neural Information Processing Systems (NeurIPS)_, vol. 32, Vancouver, Canada, 2019, pp. 8024–8035, doi: 10.48550/arXiv.1912.01703.  
[68] P. Iakubovskii, _Segmentation Models PyTorch_, version 0.6.0. GitHub. [Online]. Available: https://github.com/qubvel-org/segmentation_models.pytorch (accessed Dec. 10, 2026).  
[69] D. S. Kerby, “The Simple Difference Formula: An Approach to Teaching Nonparametric Correlation,” _Comprehensive Psychology_, vol. 3, art. no. 11.IT.3.1, Jan. 2014, doi: 10.2466/11.it.3.1.  
[70] F. Wilcoxon, “Individual comparisons by ranking methods,” _Biometrics Bulletin_, vol. 1, no. 6, pp. 80–83, Dec. 1945, doi: 10.2307/3001968.  
[71] V. Spasev, I. Dimitrovski, I. Kitanovski, and P. Lameski, “Benchmarking Lightweight Semantic Segmentation for Crop and Weed Perception in Real Time on Embedded Edge Hardware,” _AgriEngineering_, vol. 8, no. 12, art. no. 538, Dec. 2026, doi: 10.3390/agriengineering8120538.  
[72] Y. Sun, D. Liang, S.-Y. Li, S. Chen, and S.-J. Huang, “Handling Noisy Annotation for Remote Sensing Semantic Segmentation via Boundary-Aware Knowledge Distillation,” _IEEE Transactions on Geoscience and Remote Sensing_, vol. 63, pp. 1–20, 2025, doi: 10.1109/tgrs.2025.3562073.  
[73] M. H. Tieu, S. Kumar, A. Kumar, and K. Kothari, “A controlled comparison of U-Net, DeepLabV3 and DeepLabV3 + for multi-class semantic segmentation of high-resolution UAV RGB imagery,” _Applied Geomatics_, vol. 18, no. 4, art. no. 175, Dec. 2026, doi: 10.1007/s12518-026-00828-6.  
[74] I. Aydin, E. Güçlü, T. K. Şener, and E. Akin, “Explainable flood damage assessment using multi-atrous self-attention and vision-language integration,” _Artificial Intelligence in Geosciences_, vol. 7, no. 1, art. no. 100192, Mar. 2026, doi: 10.1016/j.aiig.2026.100192.  
[75] W. Wu and J. Tao, “DC4Former: Orientation-Stable UAV Disaster Image Segmentation via Diagonal-Complemented C4 Consistency,” _Remote Sensing_, vol. 18, no. 17, art. no. 2896, Aug. 2026, doi: 10.3390/rs18172896.  
