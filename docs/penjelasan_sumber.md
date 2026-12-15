# Penjelasan Proyek FloodNet: dari Nol sampai Paper

> Dokumen belajar dan bahan presentasi (PRD §15). Bahasa sederhana, banyak analogi.
> Angka hasil di dokumen ini **tidak diketik tangan**: semuanya diisi otomatis dari laporan `floodnet report`
> oleh `python scripts\build_penjelasan.py`. Ubah teksnya di `docs/penjelasan_sumber.md`, bukan di `PENJELASAN.md`.

Isi:

1. [Konsep dasar](#1-konsep-dasar)
2. [Alur proyek dari unduh data sampai paper](#2-alur-proyek-dari-unduh-data-sampai-paper)
3. [Kode inti, baris demi baris](#3-kode-inti-baris-demi-baris)
4. [Cara membaca tabel dan grafik](#4-cara-membaca-tabel-dan-grafik)
5. [Jawaban RQ1–RQ5](#5-jawaban-rq1rq5)
6. [Pertanyaan saat presentasi dan jawabannya](#6-pertanyaan-saat-presentasi-dan-jawabannya)

Singkatan model yang dipakai di seluruh dokumen:

| Kode | Model | Peran |
|---|---|---|
| M1 | {{M.M1.display|str}} | model utama 1 |
| M2 | {{M.M2.display|str}} | model utama 2 |
| M3 | {{M.M3.display|str}} | kontrol: encoder sama dengan M1, decoder sama dengan M2 |

---

## 1. Konsep dasar

### 1.1 Segmentasi semantik: biner vs multikelas

Bayangkan kita punya foto drone setelah banjir dan sekotak spidol warna. **Segmentasi semantik** berarti mewarnai
*setiap piksel* foto sesuai jenis bendanya: piksel jalan diwarnai abu-abu, piksel air biru muda, piksel pohon biru
tua, dan seterusnya. Hasilnya disebut **mask** atau peta segmentasi, ukurannya sama dengan foto.

- **Biner**: hanya dua spidol, misalnya "banjir" dan "bukan banjir". Cukup untuk peta genangan.
- **Multikelas**: banyak spidol. FloodNet punya {{C.classes.num_classes|int}} kelas, misalnya *Building Flooded*,
  *Road Non-Flooded*, *Vehicle*, *Pool*. Ini jauh lebih berguna untuk tim SAR ("jalan mana yang masih bisa dilewati?"),
  tetapi lebih sulit karena model harus membedakan hal yang mirip, misalnya jalan tergenang vs air sungai.

ID kelas di mask FloodNet (diverifikasi dari data di F2, bukan hanya dari README):

| ID | Kelas | ID | Kelas |
|---|---|---|---|
| 0 | Background | 5 | Water |
| 1 | Building Flooded | 6 | Tree |
| 2 | Building Non-Flooded | 7 | Vehicle |
| 3 | Road Flooded | 8 | Pool |
| 4 | Road Non-Flooded | 9 | Grass |

### 1.2 Logit, softmax, dan argmax

Untuk setiap piksel, model mengeluarkan {{C.classes.num_classes|int}} angka mentah yang disebut **logit**, satu per
kelas. Logit belum bisa dibaca sebagai peluang.

- **Softmax** mengubah ke-{{C.classes.num_classes|int}} logit menjadi peluang yang jumlahnya 1. Analogi: sepuluh juri
  memberi nilai bebas, lalu softmax mengubahnya menjadi persentase suara, misalnya "70% Water, 20% Road Flooded, ...".
- **Argmax** memilih kelas dengan peluang terbesar. Ini yang menjadi warna akhir piksel.

Saat **latihan**, loss memakai peluang dari softmax (supaya model tahu seberapa yakin ia salah). Saat **prediksi**,
cukup argmax.

### 1.3 Encoder dan decoder

Hampir semua model segmentasi terdiri dari dua bagian:

- **Encoder** = "mata yang meringkas". Foto diperkecil bertahap (1024 → 512 → 256 → ...), sambil mengenali pola dari yang
  sederhana (tepi, warna) sampai yang rumit (atap rumah, mobil). Hasilnya peta kecil yang "paham isi" tetapi kehilangan
  detail posisi.
- **Decoder** = "tangan yang menggambar ulang". Peta kecil tadi dibesarkan lagi sampai seukuran foto agar setiap piksel
  dapat label.

Di proyek ini encoder-nya **ResNet**, decoder-nya **U-Net** atau **DeepLabV3+**.

### 1.4 U-Net

U-Net berbentuk huruf U: sisi kiri turun (encoder), sisi kanan naik (decoder). Kekhasannya adalah **skip connection**:
di setiap tingkat ukuran, fitur dari encoder disalin langsung ke decoder.

Analogi: kita meringkas buku menjadi satu halaman (encoder), lalu menulis ulang bukunya (decoder). Tanpa skip
connection, detail seperti nama tokoh hilang. Skip connection itu seperti **catatan pinggir per bab** yang kita bawa
saat menulis ulang, sehingga detail halus (batas mobil, tepi jalan) bisa dipulihkan.

Di M1, decoder punya lima tahap dengan lebar kanal {{C.models.m1_unet_r34.arch_params.decoder_channels|list}}.

### 1.5 DeepLabV3+: konvolusi atrous dan ASPP

- **Konvolusi atrous (dilated)**: filter konvolusi yang "berlubang". Filter 3×3 biasa melihat 3×3 piksel; dengan laju
  dilasi 12, titik-titiknya berjarak 12 piksel sehingga jangkauannya luas tanpa menambah bobot. Analogi: melihat lewat
  **jaring** yang lubangnya lebar, sehingga satu pandangan mencakup area yang luas.
- **ASPP (Atrous Spatial Pyramid Pooling)**: beberapa konvolusi atrous dengan laju berbeda dijalankan **bersamaan**,
  lalu hasilnya digabung. Analogi: memotret satu tempat dengan **beberapa lensa zoom sekaligus**, dari lensa dekat
  sampai lensa lebar. Model jadi tahu konteks: "genangan ini menyambung ke jalan, berarti ini Road Flooded, bukan
  kolam".
- **"+"** pada DeepLabV3+ adalah decoder ringan yang menambahkan satu skip connection dari fitur beresolusi tinggi
  (stride 4) agar batas objek lebih tajam.

Di M2 dan M3: output stride {{C.models.m2_deeplab_r50.arch_params.encoder_output_stride|int}}, laju ASPP
{{C.models.m2_deeplab_r50.arch_params.decoder_atrous_rates|list}} (bawaan pustaka smp; DeepLabV3 asli memakai 6, 12,
18, dan perbedaan ini disebut di paper).

**Perbedaan intinya:** U-Net mengandalkan banyak catatan pinggir (detail lokal di setiap skala), sedangkan DeepLabV3+
mengandalkan banyak lensa (konteks luas) dan hanya satu catatan pinggir.

### 1.6 ResNet-34 vs ResNet-50

**ResNet** adalah encoder yang memakai **sambungan residual**: setiap blok menambahkan masukannya ke keluarannya
(*x + f(x)*). Analogi: setiap murid di barisan estafet boleh meneruskan pesan asli **plus** catatan tambahannya,
sehingga pesan tidak hilang walau barisannya panjang. Karena itu jaringan bisa dibuat dalam tanpa sulit dilatih.

- **ResNet-34**: 34 lapis, blok sederhana (dua konvolusi 3×3).
- **ResNet-50**: 50 lapis, blok *bottleneck* (1×1 → 3×3 → 1×1), fitur akhirnya lebih "lebar" (2048 kanal vs 512).

Lebih dalam belum tentu jauh lebih baik. Hasil proyek ini justru menunjukkan efek encoder kecil (bagian 5).

### 1.7 Transfer learning

Encoder tidak dilatih dari nol, melainkan mulai dari bobot **ImageNet** (1,2 juta foto sehari-hari). Analogi: merekrut
**orang yang sudah pandai mengenali benda**, lalu cukup diajari istilah banjir, daripada mengajari bayi dari awal.
Hasilnya pelatihan lebih cepat dan butuh data lebih sedikit. Karena itu foto dinormalisasi dengan rerata dan simpangan
baku ImageNet (`preprocess.normalize_mean/std`), supaya "bahasa warnanya" sama dengan saat encoder dulu belajar.

### 1.8 Loss: Cross Entropy dan Dice

**Loss** adalah angka "seberapa salah" model. Pelatihan = mengubah bobot sedikit demi sedikit agar loss turun.

- **Cross Entropy (CE)** menilai **setiap piksel**: makin kecil peluang yang diberikan ke kelas yang benar, makin besar
  hukumannya. Karena dirata-rata atas piksel, kelas yang pikselnya banyak (Grass) paling berpengaruh. Analogi: ujian
  pilihan ganda dengan ribuan soal Grass dan hanya sedikit soal Vehicle; nilai total hampir hanya ditentukan soal Grass.
- **Dice** menilai **tumpang-tindih per kelas** (seberapa pas "cetakan" prediksi dengan label), lalu dirata-rata antar
  kelas. Setiap kelas berbobot sama, jadi Vehicle sama pentingnya dengan Grass.
- Proyek ini memakai **CE + Dice** dengan bobot {{C.base.train.loss.ce_weight|f0}} : {{C.base.train.loss.dice_weight|f0}}
  dan tanpa bobot kelas: CE menjaga setiap piksel, Dice menjaga kelas kecil.

### 1.9 Metrik: IoU, mIoU, Dice, akurasi piksel

Semua metrik dihitung dari empat jenis piksel untuk setiap kelas *k*:

- **TP** (true positive): label *k*, ditebak *k*.
- **FP** (false positive): ditebak *k*, padahal bukan.
- **FN** (false negative): label *k*, ditebak kelas lain.

| Metrik | Rumus | Analogi |
|---|---|---|
| IoU kelas *k* | TP / (TP + FP + FN) | Dua lembar plastik transparan (label & tebakan) ditumpuk: luas bagian yang **tumpang-tindih** dibagi luas **gabungan** keduanya |
| mIoU | rata-rata IoU semua kelas | rapor: rata-rata nilai **semua mata pelajaran**, bukan hanya yang mudah |
| Dice kelas *k* | 2TP / (2TP + FP + FN) | mirip IoU tetapi lebih "murah hati" (selalu ≥ IoU) |
| Akurasi piksel | piksel benar / semua piksel | bisa menipu: menebak semua piksel "Grass" sudah benar ±{{T6.Grass.pixel_fraction_test|pct0}}% |
| Rerata akurasi kelas | rata-rata (TP / piksel label) per kelas | seberapa banyak piksel tiap kelas yang "ketemu" |

**mIoU adalah metrik utama** karena adil terhadap kelas kecil.

### 1.10 Confusion matrix

Tabel {{C.classes.num_classes|int}} × {{C.classes.num_classes|int}}: **baris = label sebenarnya**, **kolom = tebakan
model**. Diagonal = benar. Sel di luar diagonal menunjukkan "kelas apa tertukar menjadi apa". Analogi: daftar absen
yang mencatat "murid A dipanggil dengan nama siapa". Kalau baris *Road Flooded* punya angka besar di kolom *Water*,
artinya jalan tergenang sering dikira air.

Di laporan, confusion matrix dinormalisasi **per baris** (persen), jadi setiap baris berjumlah 100%.

### 1.11 Ketidakseimbangan kelas

Di data uji, Grass menempati {{T6.Grass.pixel_fraction_test|pct1}}% piksel, sedangkan Vehicle hanya
{{T6.Vehicle.pixel_fraction_test|pct2}}% dan Pool {{T6.Pool.pixel_fraction_test|pct2}}%. Model yang "malas" bisa
mendapat akurasi piksel tinggi hanya dengan sering menebak Grass. Penangkalnya di proyek ini: metrik mIoU, loss Dice,
dan analisis per kelas.

### 1.12 Train, validation, test, dan seed

- **Train** ({{T6.n_images.pixel_fraction_train|int}} foto): bahan belajar.
- **Validation** ({{T6.n_images.pixel_fraction_val|int}} foto): **ujian latihan**, dipakai untuk memilih epoch terbaik dan
  menghentikan pelatihan lebih awal (*early stopping*, sabar {{C.base.train.early_stopping.patience|int}} epoch).
- **Test** ({{T6.n_images.pixel_fraction_test|int}} foto): **ujian akhir**, dibuka **sekali** di akhir. Kalau test dipakai
  untuk memilih apa pun, nilainya jadi bocoran soal dan tidak jujur lagi.
- **Seed** = angka awal pengacak (urutan foto, augmentasi, dropout). Seed berbeda → hasil sedikit berbeda. Kita memakai
  {{C.base.experiment.seeds|list}} agar tahu seberapa "goyah" hasil bila pelatihan diulang. Analogi: menimbang tiga kali
  dan melaporkan rata-ratanya, bukan sekali saja.

### 1.13 Bootstrap dan selang kepercayaan (CI)

Data uji hanya {{T6.n_images.pixel_fraction_test|int}} foto. Kalau fotonya sedikit berbeda, mIoU juga sedikit berubah.
**Bootstrap** menirukan hal ini: ambil acak {{T6.n_images.pixel_fraction_test|int}} foto *dengan pengembalian* (foto yang
sama boleh terambil lebih dari sekali), hitung ulang mIoU, ulangi {{C.base.stats.bootstrap_resamples|int}} kali.
**CI 95%** = rentang yang memuat 95% hasil tengah. Analogi: mengocok ulang soal ujian berkali-kali untuk melihat seberapa
stabil nilai seorang murid.

Semua model memakai **kocokan yang sama** (berpasangan), sehingga selisih antar-model juga punya CI.

### 1.14 Uji Wilcoxon, koreksi Holm, dan rank-biserial

- **Wilcoxon signed-rank (berpasangan)**: setiap foto uji dinilai oleh dua model. Untuk setiap foto dihitung selisihnya,
  lalu diuji apakah selisih itu **cenderung** positif atau negatif. Tidak perlu asumsi distribusi normal. Analogi: dua
  koki memasak menu yang sama untuk 448 tamu; setiap tamu memilih koki favoritnya, lalu kita cek apakah pilihan itu
  berat sebelah atau hanya kebetulan.
- **Nilai p**: peluang mendapat selisih sebesar ini **kalau sebenarnya kedua model sama saja**. Kecil (< α =
  {{C.base.stats.alpha|f2}}) → selisihnya kecil kemungkinannya kebetulan.
- **Koreksi Holm**: kita melakukan tiga perbandingan. Makin banyak uji, makin besar peluang satu "signifikan palsu".
  Holm menaikkan nilai p secara bertahap supaya peluang salah total tetap ≤ α. Analogi: kalau melempar dadu tiga kali,
  peluang dapat angka enam lebih besar daripada sekali, jadi syarat "menang" diperketat.
- **Rank-biserial r** (−1 sampai 1): seberapa **besar** efeknya, bukan hanya ada atau tidak. 0 = seimbang, 1 = semua foto
  memihak model B. **Signifikan belum tentu besar**, jadi selalu lihat Δ dan r.

### 1.15 Hal teknis lain yang sering ditanya

- **Augmentasi**: foto latih diubah acak (diperbesar/diperkecil {{C.base.augment.scale_min|f1}}–{{C.base.augment.scale_max|f1}}×,
  dipotong {{C.base.train.crop_size|f0}}×{{C.base.train.crop_size|f0}}, dibalik, diputar 90°, warna digeser, diburamkan)
  supaya model tidak menghafal. Mask ikut diubah **secara geometri**, tidak ikut diubah warnanya.
- **AdamW + warmup + cosine**: AdamW mengatur langkah belajar per bobot; *weight decay* menjaga bobot tidak membengkak.
  Laju belajar (lr {{C.base.train.optimizer.lr|f4}}) dinaikkan perlahan selama {{C.base.train.scheduler.warmup_epochs|int}}
  epoch pertama (pemanasan), lalu diturunkan mengikuti kurva cosinus (seperti mengerem halus sebelum berhenti).
- **AMP (presisi campuran)**: sebagian hitungan GPU memakai float16 agar lebih cepat dan hemat memori; loss tetap
  float32.
- **Checkpoint & resume**: setiap epoch disimpan `last.pt` (untuk melanjutkan) dan `best.pt` (mIoU val terbaik). Kalau
  laptop mati, `floodnet train` melanjutkan dari epoch terakhir dengan keadaan pengacak yang sama.

---

## 2. Alur proyek dari unduh data sampai paper

| Fase | Yang dikerjakan | Perintah / berkas | Kenapa |
|---|---|---|---|
| F0 | Rencana: PRD, keputusan, hipotesis H1–H5 dikunci | `docs/PRD.md` | Hipotesis ditulis sebelum hasil terlihat agar tidak "menyesuaikan cerita" |
| F1 | Kerangka kode, konfigurasi | `configs/*.yaml`, `floodnet config` | Semua angka di satu tempat; kode tidak berisi angka ajaib |
| F2 | Penulis mengunduh FloodNet ke `data/raw/`; cek data; cache | `floodnet check`, `floodnet cache` | Memastikan jumlah foto, ID kelas, rotasi EXIF; foto 4000×3000 diperkecil sekali ke {{C.base.preprocess.cache_width|f0}}×{{C.base.preprocess.cache_height|f0}} |
| F3 | Loss, loop latih, evaluasi, uji cepat | `floodnet train`, `floodnet all --smoke` | Jalur lengkap diuji di data sintetis dulu |
| F4 | Statistik, efisiensi, laporan | `floodnet efficiency`, `floodnet report` | Aturan statistik ditetapkan sebelum test dilihat |
| F5 | Training {{T0.n_runs|int}} run di GPU (latar, bisa dilanjutkan) | `scripts\train_windows.ps1 start` | Total ±{{T0.total_train_hours|f0}} jam GPU |
| F6 | Evaluasi test **sekali**, laporan, analisis kasus gagal | `floodnet evaluate`, `floodnet report` | Hasil akhir yang jujur |
| F7 | Kajian pustaka, verifikasi referensi | `scripts\verify_references.py` | Rujukan dicek via Crossref; klaim dicocokkan dengan isi paper |
| F8 | Naskah paper Inggris + draf Indonesia | `scripts\build_paper.py` | Angka di naskah diisi otomatis dari laporan |
| F9 | Dokumen ini | `scripts\build_penjelasan.py` | Bahan belajar & presentasi |
| F10 | Rilis repo publik | README final | Orang lain bisa mengulang |

Aliran datanya:

```
data/raw (foto 4000×3000 + mask)
   └─ floodnet check ──> daftar split resmi + statistik kelas
   └─ floodnet cache ──> cache 1024×768 (PNG)
          └─ floodnet train (×9: 3 model × 3 seed) ──> results/runs/<model>/seed<n>/best.pt
                 └─ floodnet evaluate (test, sekali) ──> confusion matrix per foto + prediksi
                        └─ floodnet report ──> tabel T0–T7, grafik G2–G8, RINGKASAN.md
                               └─ build_paper.py ──> paper_en.docx, paper_id.docx
```

---

## 3. Kode inti, baris demi baris

### 3.1 Dataset dan augmentasi (`src/floodnet_seg/data/`)

**Urutan acak yang bisa diulang** (`dataset.py`):

```python
order = np.random.default_rng([self.seed, self.epoch]).permutation(self.n_items)
return iter((self.epoch, int(i)) for i in order)
```

- Baris 1: membuat pengacak dari pasangan (seed, epoch), lalu mengacak urutan indeks foto. Seed dan epoch yang sama
  selalu menghasilkan urutan yang sama.
- Baris 2: setiap foto dikirim bersama nomor epoch-nya, supaya augmentasinya juga bisa ditentukan.

**Mengambil satu foto latih**:

```python
epoch, index = key
image, mask = self.read(index)
x, y = self.transform(image, mask, np.random.default_rng([self.seed, epoch, index]))
```

- `read` membaca foto RGB dan mask dari cache.
- Pengacak dibuat dari (seed, epoch, indeks): foto ke-*i* di epoch ke-*e* **selalu** mendapat augmentasi yang sama,
  berapa pun jumlah proses pemuat data dan walau pelatihan sempat terputus. Ini kunci reprodusibilitas.

**Augmentasi geometri** (`transforms.py`, `TrainTransform.geometric`):

```python
image, mask = random_scale(image, mask, rng, aug.scale_min, aug.scale_max, self.interpolation)
image, mask = pad_to(image, mask, self.crop_size, self.ignore_index, rng)
image, mask = random_crop(image, mask, self.crop_size, rng)
if rng.random() < aug.hflip_p:
    image, mask = image[:, ::-1], mask[:, ::-1]
```

- `random_scale`: foto diperbesar/diperkecil acak; **mask selalu memakai interpolasi *nearest*** agar isinya tetap ID
  kelas bulat (tidak ada "kelas 4,5").
- `pad_to`: bila foto lebih kecil dari ukuran potongan, tepinya ditambah. Foto diberi hitam, mask diberi
  `ignore_index` ({{C.base.dataset.ignore_index|int}}) sehingga piksel tambahan **tidak dihitung** di loss maupun metrik.
- `random_crop`: memotong kotak {{C.base.train.crop_size|f0}}×{{C.base.train.crop_size|f0}} di posisi acak.
- `[:, ::-1]`: membalik kiri-kanan. Foto dan mask dibalik **bersama**, sehingga label tetap menempel pada objeknya.

**Augmentasi warna dan normalisasi** (`TrainTransform.__call__`):

```python
x = image.astype(np.float32) / _MAX_UINT8
x = color_jitter(x, rng, aug.brightness, aug.contrast, aug.saturation, aug.hue_degrees)
if rng.random() < aug.gaussian_blur_p:
    sigma = rng.uniform(*aug.gaussian_blur_sigma)
    x = cv2.GaussianBlur(x, (0, 0), sigma)
return self.normalizer(x), mask.astype(np.int64)
```

- Piksel 0–255 diubah ke 0–1.
- `color_jitter` mengubah kecerahan, kontras, saturasi, dan hue **hanya pada foto** (mask tidak punya warna).
- Blur Gaussian kadang diterapkan, meniru foto drone yang sedikit goyang.
- `normalizer` mengurangi rerata ImageNet dan membagi dengan simpangan bakunya, lalu mengubah susunan menjadi
  (kanal, tinggi, lebar) seperti yang diminta PyTorch.

Validasi dan test memakai `EvalTransform`: foto utuh {{C.base.preprocess.cache_width|f0}}×{{C.base.preprocess.cache_height|f0}},
**tanpa augmentasi**, hanya normalisasi.

### 3.2 Membangun model (`src/floodnet_seg/models/factory.py`)

```python
architecture = getattr(smp, model_cfg.architecture, None)
return architecture(
    encoder_name=model_cfg.encoder_name,
    encoder_weights=model_cfg.encoder_weights if pretrained else None,
    classes=num_classes,
    activation=None,
    **model_cfg.arch_params,
)
```

- Nama arsitektur (`Unet` atau `DeepLabV3Plus`) diambil dari `configs/models/*.yaml`, lalu kelasnya dicari di pustaka
  `segmentation_models_pytorch`.
- `encoder_weights`: `imagenet` untuk training sungguhan; `None` (bobot acak) untuk tes cepat.
- `classes`: jumlah kanal keluaran = jumlah kelas.
- `activation=None`: model mengeluarkan logit; softmax dihitung di loss, argmax saat prediksi.
- `**arch_params`: semua detail arsitektur (lebar decoder, laju ASPP, ...) diteruskan dari YAML, jadi tidak ada angka
  arsitektur di kode.

### 3.3 Loss CE + Dice (`src/floodnet_seg/models/losses.py`)

```python
logits = logits.float()
valid = target != self.ignore_index
ce = F.cross_entropy(logits, target, ignore_index=self.ignore_index)
probs = logits.softmax(dim=1)
one_hot = F.one_hot(safe_target, self.num_classes).permute(0, 3, 1, 2).float() * valid_f
probs = probs * valid_f
intersection = (probs * one_hot).sum(dims)
cardinality = probs.sum(dims) + one_hot.sum(dims)
dice_per_class = (2 * intersection + self.dice_smooth) / (cardinality + self.dice_smooth)
present = one_hot.sum(dims) > 0
dice_loss = 1 - dice_per_class[present].mean()
total = self.ce_weight * ce + self.dice_weight * dice_loss
```

1. Logit diubah ke float32 agar hitungan loss tetap teliti walau model berjalan dengan AMP.
2. `valid` menandai piksel yang **bukan** padding.
3. Cross entropy per piksel, otomatis melewati piksel `ignore_index`.
4. Softmax: logit menjadi peluang per kelas.
5. Label diubah menjadi *one-hot* (satu kanal per kelas: 1 kalau piksel itu kelas tersebut, 0 kalau bukan); piksel
   padding dinolkan.
6. Peluang di piksel padding juga dinolkan.
7. **Irisan** per kelas: jumlah peluang di piksel yang memang kelas itu (versi "lunak" dari TP).
8. **Kardinalitas**: jumlah peluang + jumlah piksel label (versi lunak dari 2TP + FP + FN).
9. Dice per kelas; `dice_smooth` ({{C.base.train.loss.dice_smooth|f0}}) mencegah pembagian nol.
10. `present`: hanya kelas yang **muncul di batch** yang dihitung. Kelas yang tidak ada tidak memberi nilai sempurna atau
    buruk yang semu.
11. Dice loss = 1 − rata-rata Dice (makin pas → makin kecil).
12. Loss total = jumlah berbobot keduanya.

### 3.4 Loop latih (`src/floodnet_seg/training/trainer.py`)

```python
for images, masks, _ in bar:
    with autocast(device, use_amp):
        logits = model(images)
    loss, parts = criterion(logits, masks)
    optimizer.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
    scheduler.step()
```

- `model(images)`: **forward pass**, foto masuk, logit keluar (dalam mode AMP bila di GPU).
- `criterion`: hitung loss CE + Dice.
- `zero_grad`: hapus gradien dari batch sebelumnya.
- `backward()`: **backpropagation**, hitung arah perubahan setiap bobot agar loss turun. `scaler` memperbesar loss
  sementara supaya gradien float16 tidak "hilang" karena terlalu kecil.
- `scaler.step(optimizer)`: AdamW mengubah bobot (gradien dikecilkan kembali dulu).
- `scheduler.step()`: perbarui laju belajar (warmup lalu cosinus) **setiap batch**.

Setelah satu epoch selesai:

```python
val = evaluate_loader(model, val_loader, device, num_classes, ignore_index, use_amp, criterion=criterion)
vm = metrics_from_confusion(val.confusion)
improved = vm.miou > state.best_miou
...
if state.since_best >= tr.early_stopping.patience:
    stop_reason = STOP_EARLY
```

- Model dinilai pada **validation** (bukan test).
- Kalau mIoU val lebih baik dari rekor, `best.pt` disimpan dan penghitung "sejak terbaik" di-nol-kan.
- Kalau {{C.base.train.early_stopping.patience|int}} epoch berturut-turut tidak membaik, pelatihan berhenti (*early
  stopping*). Kalau tidak, berhenti di epoch {{C.base.train.max_epochs|int}}.
- Setiap epoch juga menyimpan `last.pt` berisi bobot, optimizer, scheduler, scaler, dan keadaan pengacak. Ditambah
  "sidik jari" konfigurasi: kalau konfigurasi berubah, run lama **tidak** dilanjutkan diam-diam.

### 3.5 Metrik (`src/floodnet_seg/evaluation/metrics.py`)

**Confusion matrix satu foto** dihitung di GPU dengan satu trik:

```python
valid = target != ignore_index
index = target[valid].long() * num_classes + pred[valid].long()
return torch.bincount(index, minlength=num_classes * num_classes).reshape(num_classes, num_classes)
```

- Setiap pasangan (label *g*, tebakan *p*) diubah menjadi satu nomor `g × C + p`, misalnya label 3 tebakan 5 →
  3 × 10 + 5 = 35.
- `bincount` menghitung berapa kali tiap nomor muncul (seperti menghitung suara per kotak).
- Hasilnya dilipat kembali menjadi matriks C × C.

**Metrik dari confusion matrix**:

```python
tp = np.diag(cm)
gt = cm.sum(axis=1)
pred = cm.sum(axis=0)
fp, fn = pred - tp, gt - tp
iou = _safe_div(tp, tp + fp + fn)
```

- Diagonal = TP. Jumlah baris = semua piksel label kelas itu. Jumlah kolom = semua piksel yang ditebak kelas itu.
- FP = ditebak kelas itu dikurangi yang benar; FN = label kelas itu dikurangi yang benar.
- `_safe_div` memberi NaN kalau penyebutnya nol (kelas tidak ada sama sekali), dan NaN tidak ikut dirata-rata.

Untuk hasil utama, confusion matrix **semua foto test dijumlahkan dulu**, lalu metrik dihitung sekali ("confusion
matrix gabungan"). Untuk uji statistik, dipakai **mIoU per foto**.

### 3.6 Statistik (`src/floodnet_seg/evaluation/stats.py`)

**Bootstrap yang cepat**:

```python
idx = rng.integers(0, n_items, size=(resamples, n_items))
...
pooled = weights @ cms.reshape(n, c * c).astype(np.float64)
```

- Baris 1: untuk setiap resampel, pilih acak foto sebanyak N (boleh berulang).
- Jumlah kemunculan tiap foto disusun jadi matriks bobot (B × N). Satu perkalian matriks menjumlahkan confusion matrix
  per foto sesuai bobotnya, untuk **semua** resampel sekaligus. Ini jauh lebih cepat daripada {{C.base.stats.bootstrap_resamples|int}}
  kali perulangan.

**Wilcoxon berpasangan**:

```python
d = b - a
nonzero = d[d != 0]
method = "exact" if nonzero.size <= _WILCOXON_EXACT_MAX_N and not has_ties else "approx"
res = sps.wilcoxon(nonzero, alternative="two-sided", method=method)
```

- Selisih per foto = skor model B − skor model A (positif = B lebih baik).
- Selisih nol dibuang (aturan Wilcoxon asli).
- Dengan ≤ 50 pasangan tanpa nilai kembar dipakai p eksak; di proyek ini {{T6.n_images.pixel_fraction_test|int}}
  foto, jadi dipakai pendekatan normal.

**Rank-biserial**:

```python
ranks = sps.rankdata(np.abs(d))
return float((ranks[d > 0].sum() - ranks[d < 0].sum()) / ranks.sum())
```

- Besar selisih diberi peringkat (yang paling besar dapat peringkat tertinggi), lalu dihitung proporsi peringkat yang
  memihak B dikurangi yang memihak A.

**Holm**:

```python
order = np.argsort(p, kind="stable")
adjusted_sorted = np.minimum(np.maximum.accumulate((m - np.arange(m)) * p[order]), 1.0)
```

- Urutkan nilai p dari terkecil. Yang terkecil dikali m (= 3), berikutnya dikali 2, lalu 1.
- `maximum.accumulate` memastikan p terkoreksi tidak pernah turun saat urutan naik; `minimum(..., 1)` membatasi
  maksimum 1.

---

## 4. Cara membaca tabel dan grafik

Semua ada di `results/report/` (dibangun ulang oleh `floodnet report`; tidak di-commit). Versi paper (bahasa Inggris,
300 DPI) ada di `results/paper/figures/`.

### Tabel

| Tabel | Isi | Cara membaca |
|---|---|---|
| T0 `T0_status_run.csv` | Status 9 run: epoch, epoch terbaik, mIoU val terbaik, alasan berhenti, waktu latih | Cek semua run "dievaluasi". mIoU val **hanya** untuk memilih checkpoint, bukan hasil akhir |
| T1 `T1_utama.csv` | Hasil utama test per model: mIoU, CI, mDice, akurasi piksel, rerata akurasi kelas, mIoU kelompok tergenang | Angka = rerata 3 seed; ± = simpangan baku antar-seed (kegoyahan); CI = rentang bila foto test sedikit berbeda |
| T2 `T2_per_kelas.csv` | IoU per kelas per model + selisih dengan CI | Selisih positif = model kedua lebih baik. Deskriptif, tanpa klaim signifikansi per kelas |
| T2b `T2b_tertukar.csv` | Pasangan kelas yang paling sering tertukar | "Background → Water 49%" = 49% piksel berlabel Background ditebak Water |
| T3 `T3_statistik.csv` | Wilcoxon + Holm untuk 3 perbandingan | Lihat Δ (besar selisih), p Holm (kebetulan atau tidak), r (ukuran efek), menang/kalah/seri (jumlah foto) |
| T4 `T4_efisiensi.csv` | Parameter, GFLOPs, latensi GPU/CPU, waktu latih | Lebih kecil = lebih ringan/cepat. Latensi = median waktu proses 1 foto |
| T5 `T5_kasus_gagal.csv` | 5 foto ber-mIoU terendah per model + dugaan penyebab | Dugaan penyebab ditulis penulis setelah melihat fotonya (`docs/catatan_kasus_gagal.yaml`) |
| T6 `T6_data.csv` | Jumlah foto dan porsi piksel tiap kelas per split | Lihat ketimpangan kelas |
| T7 `T7_literatur.csv` | Angka FloodNet dari paper lain + penelitian ini | **Tidak bisa dibandingkan langsung**: kelas, split, resolusi, dan himpunan evaluasi berbeda |

### Grafik

| Grafik | Isi | Cara membaca |
|---|---|---|
| G1 (paper) | Alur penelitian + desain M1/M3/M2 | Panah "decoder effect" = M1 → M3; "encoder effect" = M3 → M2 |
| G2 `G2_distribusi_kelas.png` | Porsi piksel per kelas (skala log) | Skala log: setiap garis bantu = 10× lipat. Vehicle dan Pool jauh lebih sedikit dari Grass |
| G3 `G3_iou_per_kelas.png` | IoU per kelas tiga model, garis = ± sd | Batang lebih panjang = lebih baik; garis ± pendek = stabil antar-seed |
| G4 `G4_confusion.png` | Confusion matrix per model (% per baris, seed 42) | Diagonal gelap = bagus. Kotak gelap di luar diagonal = kelas tertukar |
| G5 `G5_kurva_latih.png` | Loss latih/val dan mIoU val per epoch, tiap seed | Loss turun dan mIoU naik lalu mendatar = konvergen. Penanda = epoch terpilih |
| G6 `G6_contoh_prediksi.png` | Foto, label, prediksi tiga model untuk 4 foto | Foto dipilih **otomatis** merata menurut peringkat mIoU (bukan dipilih yang bagus saja) |
| G7 `G7_akurasi_latensi.png` | mIoU vs latensi (GPU & CPU) | Pojok **kiri atas** = ideal (akurat dan cepat) |
| G8 `G8_kasus_gagal_M*.png` | 5 foto terburuk per model | Bandingkan label dan prediksi: sering label yang salah, bukan modelnya |

---

## 5. Jawaban RQ1–RQ5

Lima hipotesis ini ditulis di PRD §2.3 **sebelum training** (dan disebut di Pendahuluan paper), lalu dijawab di bawah:

| H | Dugaan awal | Status |
|---|---|---|
| H1 | DeepLabV3+ ResNet-50 setidaknya setara U-Net ResNet-34 dalam mIoU (konteks ASPP + encoder lebih besar) | didukung |
| H2 | Dengan encoder sama (ResNet-34), selisih karena decoder lebih kecil daripada selisih M1 vs M2 | didukung |
| H3 | U-Net lebih baik pada objek kecil/tipis (kendaraan, kolam) karena skip connection multi-skala | sebagian |
| H4 | Kelas tersulit: kendaraan, kolam, dan kelas tergenang (Building/Road Flooded) | sebagian |
| H5 | DeepLabV3+ ResNet-50 lebih berat dan lebih lambat daripada U-Net ResNet-34 | didukung |

Status di atas mengikuti aturan jawaban yang dikunci di F4 (PRD §20 v1.5) dan tercatat di `results/report/RINGKASAN.md`.

### RQ1: Seberapa baik kedua model menyegmentasi 10 kelas FloodNet?

| Model | mIoU (%) | CI 95% (%) | mDice (%) | Akurasi piksel (%) | Rerata akurasi kelas (%) |
|---|---|---|---|---|---|
| M1 | {{T1.M1.miou_mean|pct2}} ± {{T1.M1.miou_sd|pct2}} | {{T1.M1.miou_ci_low|pct2}}–{{T1.M1.miou_ci_high|pct2}} | {{T1.M1.mdice_mean|pct2}} | {{T1.M1.pixel_acc_mean|pct2}} | {{T1.M1.mean_class_acc_mean|pct2}} |
| M2 | {{T1.M2.miou_mean|pct2}} ± {{T1.M2.miou_sd|pct2}} | {{T1.M2.miou_ci_low|pct2}}–{{T1.M2.miou_ci_high|pct2}} | {{T1.M2.mdice_mean|pct2}} | {{T1.M2.pixel_acc_mean|pct2}} | {{T1.M2.mean_class_acc_mean|pct2}} |
| M3 (kontrol) | {{T1.M3.miou_mean|pct2}} ± {{T1.M3.miou_sd|pct2}} | {{T1.M3.miou_ci_low|pct2}}–{{T1.M3.miou_ci_high|pct2}} | {{T1.M3.mdice_mean|pct2}} | {{T1.M3.pixel_acc_mean|pct2}} | {{T1.M3.mean_class_acc_mean|pct2}} |

**Jawaban:** M2 (DeepLabV3+ ResNet-50) paling baik dengan mIoU test {{T1.M2.miou_mean|pct2}}%, M1 (U-Net ResNet-34)
{{T1.M1.miou_mean|pct2}}%. Urutannya sama di semua metrik. Simpangan baku antar-seed hanya sekitar 1 poin, jadi
hasilnya stabil. mIoU test sekitar {{X.M3.val_minus_test|pct1}}–{{X.M1.val_minus_test|pct1}} poin di bawah mIoU val
terbaik, dengan urutan model yang sama, artinya pemilihan checkpoint dari val tidak menyesatkan.

### RQ2: Apakah perbedaannya signifikan secara statistik?

**Ya.** M2 − M1 = {{T3.M2-M1.miou_diff|spct2}} poin (CI 95% {{T3.M2-M1.ci_low|spct2}} hingga
{{T3.M2-M1.ci_high|spct2}}). M2 lebih baik pada {{T3.M2-M1.wins_b|int}} dari {{T6.n_images.pixel_fraction_test|int}} foto
test, M1 lebih baik pada {{T3.M2-M1.wins_a|int}} foto, dan {{T3.M2-M1.ties|int}} seri. p Holm {{T3.M2-M1.p_holm|p}},
ukuran efek r = {{T3.M2-M1.rank_biserial|f2}} (besar). **H1 didukung.**

### RQ3: Berapa bagian dari decoder dan berapa dari encoder?

| Perbandingan | Arti | Δ mIoU (poin) | CI 95% | r | p Holm |
|---|---|---|---|---|---|
| M3 − M1 | efek **decoder** (encoder sama ResNet-34) | {{T3.M3-M1.miou_diff|spct2}} | {{T3.M3-M1.ci_low|spct2}} s.d. {{T3.M3-M1.ci_high|spct2}} | {{T3.M3-M1.rank_biserial|f2}} | {{T3.M3-M1.p_holm|p}} |
| M2 − M3 | efek **encoder** (decoder sama DeepLabV3+) | {{T3.M2-M3.miou_diff|spct2}} | {{T3.M2-M3.ci_low|spct2}} s.d. {{T3.M2-M3.ci_high|spct2}} | {{T3.M2-M3.rank_biserial|f2}} | {{T3.M2-M3.p_holm|p}} |
| M2 − M1 | total | {{T3.M2-M1.miou_diff|spct2}} | {{T3.M2-M1.ci_low|spct2}} s.d. {{T3.M2-M1.ci_high|spct2}} | {{T3.M2-M1.rank_biserial|f2}} | {{T3.M2-M1.p_holm|p}} |

**Jawaban:** sekitar **{{X.decoder_share|pct0}}%** keunggulan M2 berasal dari **decoder** dan sekitar
**{{X.encoder_share|pct0}}%** dari **encoder**. Keduanya signifikan, tetapi efek encoder kecil (r =
{{T3.M2-M3.rank_biserial|f2}}). **H2 didukung** secara formal (efek decoder < selisih total); yang lebih penting adalah
uraiannya.

**Catatan jujur (analisis eksploratif, dibuat setelah hasil test terlihat):** kelas Background labelnya bising (sebagian
sebenarnya air banjir). Tanpa Background, mIoU 9 kelas = M1 {{X.M1.miou9|pct2}}%, M2 {{X.M2.miou9|pct2}}%, M3
{{X.M3.miou9|pct2}}%, sehingga selisih M2 − M1 turun dari {{T3.M2-M1.miou_diff|pct2}} menjadi {{X.diff9.M2-M1|pct2}} poin.
Jadi sekitar separuh keunggulan M2 bergantung pada kelas yang labelnya tidak andal; sisanya terutama dari Road Flooded
dan Water.

### RQ4: Kelas mana yang paling sulit dan kesalahan apa yang paling sering?

IoU kelas tersulit (M1 / M2 / M3, %):

| Kelas | M1 | M2 | M3 |
|---|---|---|---|
| Background | {{T2.Background.M1_iou_mean|pct1}} | {{T2.Background.M2_iou_mean|pct1}} | {{T2.Background.M3_iou_mean|pct1}} |
| Road Flooded | {{T2.Road Flooded.M1_iou_mean|pct1}} | {{T2.Road Flooded.M2_iou_mean|pct1}} | {{T2.Road Flooded.M3_iou_mean|pct1}} |
| Vehicle | {{T2.Vehicle.M1_iou_mean|pct1}} | {{T2.Vehicle.M2_iou_mean|pct1}} | {{T2.Vehicle.M3_iou_mean|pct1}} |
| Pool | {{T2.Pool.M1_iou_mean|pct1}} | {{T2.Pool.M2_iou_mean|pct1}} | {{T2.Pool.M3_iou_mean|pct1}} |
| Grass (pembanding: paling mudah) | {{T2.Grass.M1_iou_mean|pct1}} | {{T2.Grass.M2_iou_mean|pct1}} | {{T2.Grass.M3_iou_mean|pct1}} |

Kesalahan yang paling sering:

- **Background → Water**: M1 {{T2b.M1.Background.Water|pct0}}%, M2 {{T2b.M2.Background.Water|pct0}}%, M3
  {{T2b.M3.Background.Water|pct0}}% piksel Background ditebak Water. Banyak yang sebenarnya **masuk akal**, karena
  sebagian label Background memang air banjir.
- **Road Flooded → Water** (M1): {{T2b.M1.Road Flooded.Water|pct0}}%. Jalan tergenang memang tampak seperti air.
- **Pool → Grass**: M1 {{T2b.M1.Pool.Grass|pct0}}%, M2 {{T2b.M2.Pool.Grass|pct0}}%, M3 {{T2b.M3.Pool.Grass|pct0}}%.
  Kolam kecil dikelilingi rumput dan mudah "tertelan".
- **Tergenang ↔ tidak tergenang** ternyata jarang: hanya {{L.M1.f2n|pct1}}% (M1), {{L.M2.f2n|pct1}}% (M2), dan
  {{L.M3.f2n|pct1}}% (M3) piksel tergenang ditebak tidak tergenang.

**H3 sebagian:** dugaan bahwa U-Net lebih baik di objek kecil hanya benar untuk Pool
({{T2.Pool.M2_minus_M1_diff|spct1}} poin untuk M2 − M1), tidak untuk Vehicle ({{T2.Vehicle.M2_minus_M1_diff|spct1}}).
**H4 sebagian:** Road Flooded, Vehicle, dan Pool memang termasuk tersulit, tetapi Building Flooded tidak.

Kasus gagal (G8/T5) menunjukkan pola berulang: semak rapat dilabel Grass tetapi ditebak Tree (FloodNet tidak punya kelas
semak), tanah berlumpur mirip air, air banjir dilabel Background, dan satu foto yang hampir seluruhnya dilabel Water
padahal sebagian rumput. **Sebagian "kesalahan model" sebenarnya kesalahan label.**

### RQ5: Bagaimana kompromi akurasi dan kecepatan?

| Model | Parameter (juta) | GFLOPs | Latensi GPU (ms) | Citra/detik GPU | Latensi CPU (ms) | mIoU (%) |
|---|---|---|---|---|---|---|
| M1 | {{T4.M1.parameters_million|f2}} | {{T4.M1.gflops|f1}} | {{T4.M1.accel_ms_median|f1}} | {{X.M1.fps_accel|f0}} | {{T4.M1.cpu_ms_median|f0}} | {{T1.M1.miou_mean|pct2}} |
| M2 | {{T4.M2.parameters_million|f2}} | {{T4.M2.gflops|f1}} | {{T4.M2.accel_ms_median|f1}} | {{X.M2.fps_accel|f0}} | {{T4.M2.cpu_ms_median|f0}} | {{T1.M2.miou_mean|pct2}} |
| M3 | {{T4.M3.parameters_million|f2}} | {{T4.M3.gflops|f1}} | {{T4.M3.accel_ms_median|f1}} | {{X.M3.fps_accel|f0}} | {{T4.M3.cpu_ms_median|f0}} | {{T1.M3.miou_mean|pct2}} |

Diukur pada {{S.gpu|str}} (GPU, presisi campuran) dan {{S.cpu|str}} ({{S.cpu_threads|int}} thread CPU), satu foto
{{C.base.preprocess.cache_width|f0}}×{{C.base.preprocess.cache_height|f0}}, median dari {{S.timed_iters|int}} ulangan.

**Jawaban:**

- M2 paling akurat tetapi paling berat: dibanding M1, parameternya {{X.ratio_M2_M1.parameters_million|x2}}, GFLOPs-nya
  {{X.ratio_M2_M1.gflops|x2}}, {{X.ratio_M2_M1.accel_ms_median|x2}} lebih lambat di GPU, dan
  {{X.ratio_M2_M1.cpu_ms_median|x2}} lebih lambat di CPU. **H5 didukung.**
- **M3 adalah kompromi terbaik**: mIoU hanya {{T3.M2-M3.miou_diff|pct2}} poin di bawah M2, tetapi paling cepat di GPU
  ({{T4.M3.accel_ms_median|f1}} ms). Walaupun GFLOPs-nya hampir sama dengan M1, M3 lebih cepat; dugaannya decoder U-Net
  bekerja di resolusi tinggi sehingga dibatasi lalu lintas memori (dugaan ini **belum diuji**).
- Untuk lapangan (laptop di posko atau perangkat di drone), M3 adalah pilihan yang paling masuk akal. Untuk analisis
  pascabencana tanpa batas waktu, M2 sedikit lebih akurat.

---

## 6. Pertanyaan saat presentasi dan jawabannya

**1. Kenapa memilih FloodNet?**
Karena ia dataset UAV pascabanjir dengan label per piksel yang paling banyak dipakai sebagai tolok ukur, punya kelas
tergenang vs tidak tergenang, dan pembagian train/val/test resminya tersedia sehingga hasilnya bisa dibandingkan.

**2. Kenapa hanya U-Net dan DeepLabV3+, bukan model terbaru seperti transformer?**
Pertanyaan penelitiannya adalah membandingkan dua baseline yang paling sering dipakai **secara adil**, karena di
literatur hasil keduanya sangat berbeda-beda. Model transformer disebut di kajian pustaka sebagai pembanding, dan menjadi
saran penelitian lanjutan.

**3. Kenapa perlu model M3? Bukankah cukup M1 vs M2?**
M1 vs M2 mengubah dua hal sekaligus (decoder dan encoder). Tanpa M3, kita tidak tahu mana yang berpengaruh. M3 berbagi
encoder dengan M1 dan decoder dengan M2, sehingga selisihnya bisa diurai: decoder sekitar {{X.decoder_share|pct0}}%,
encoder sekitar {{X.encoder_share|pct0}}%.

**4. Kenapa tiga seed? Kenapa tidak satu saja?**
Hasil deep learning berubah kalau pengacakannya berbeda. Dengan satu run, selisih kecil bisa saja kebetulan. Tiga seed
menunjukkan simpangan baku sekitar 1 poin, jauh lebih kecil dari selisih M2 − M1 ({{T3.M2-M1.miou_diff|pct2}} poin).

**5. Apakah data test pernah dipakai untuk memilih sesuatu?**
Tidak. Epoch terbaik dan early stopping memakai data validation. Test dievaluasi **sekali** setelah 9 run selesai, dan
aturan statistik ditetapkan sebelumnya (dicatat di PRD §20).

**6. mIoU terbaik {{T1.M2.miou_mean|pct0}}% kelihatannya lebih rendah dari paper lain yang sampai 80%-an. Kenapa?**
Protokolnya berbeda: banyak paper memakai 9 kelas (tanpa Background), pembagian data sendiri, ukuran input lain, dan
melaporkan skor **validasi** dari satu run. Kami memakai 10 kelas, **test resmi**, dan 3 seed. Tanpa Background, mIoU M2
menjadi {{X.M2.miou9|pct2}}%. Tabel T7 menuliskan perbedaan protokolnya per baris.

**7. Kenapa IoU Background M1 sangat rendah ({{T2.Background.M1_iou_mean|pct1}}%)?**
Sebagian piksel Background di label resmi sebenarnya air banjir. M1 menebaknya Water
({{T2b.M1.Background.Water|pct0}}%), yang secara visual masuk akal, tetapi dihitung salah. Kami **tidak** mengubah label
resmi agar sebanding dengan literatur, dan hal ini dibahas sebagai keterbatasan.

**8. Kalau Background bermasalah, apakah kesimpulannya masih berlaku?**
Masih, tetapi lebih lemah: tanpa Background, M2 tetap lebih baik dari M1 sebesar {{X.diff9.M2-M1|pct2}} poin (bukan
{{T3.M2-M1.miou_diff|pct2}}). Analisis ini kami tandai eksploratif karena dibuat setelah melihat hasil test.

**9. Apa arti "signifikan" di sini?**
Selisih per foto antara dua model kecil kemungkinannya terjadi kebetulan (p Holm < {{C.base.stats.alpha|f2}}).
Signifikan **tidak** berarti besar, jadi kami juga melaporkan Δ, CI, dan ukuran efek r.

**10. Kenapa pakai Wilcoxon, bukan uji t?**
Selisih mIoU per foto tidak dijamin berdistribusi normal (ada foto yang sangat mudah dan sangat sulit). Wilcoxon hanya
memakai peringkat sehingga lebih aman. Datanya berpasangan karena foto yang sama dinilai oleh kedua model.

**11. Kenapa pakai loss CE + Dice?**
CE stabil dan menilai setiap piksel, tetapi didominasi kelas besar. Dice memberi bobot sama ke setiap kelas sehingga
kelas kecil seperti Vehicle dan Pool tidak diabaikan. Gabungan keduanya umum dipakai untuk data timpang.

**12. Kenapa fotonya diperkecil ke {{C.base.preprocess.cache_width|f0}}×{{C.base.preprocess.cache_height|f0}}?**
Foto asli 4000×3000 terlalu besar untuk GPU 6 GB dan lambat dibaca. Ukuran ini menjaga rasio 4:3 dan detail yang cukup.
Evaluasi juga pada ukuran ini terhadap mask yang diperkecil dengan *nearest*; ini kami sebut jelas sebagai keterbatasan.

**13. Model mana yang Anda sarankan untuk dipakai di lapangan?**
M3 (DeepLabV3+ ResNet-34): akurasinya hampir sama dengan M2 dan paling cepat di GPU ({{X.M3.fps_accel|f0}} citra/detik).
Kalau waktu tidak penting, M2 paling akurat.

**14. Apa keterbatasan terbesar penelitian ini?**
(1) Label resmi bising, terutama Background; (2) hanya satu kejadian banjir (Badai Harvey), jadi belum tentu berlaku di
tempat lain; (3) hanya dua decoder, dua encoder, satu loss, dan hiperparameter tidak disetel per model; (4) latensi
diukur di satu laptop.

**15. Bagaimana orang lain bisa mengulang hasil ini?**
Semua angka ada di `configs/`, seed tetap, augmentasi ditentukan oleh (seed, epoch, indeks foto), dan setiap run
mencatat sidik jari konfigurasi serta versi perangkat lunak. Laporan, naskah, dan dokumen ini dibangun ulang otomatis
dari hasil mentah. Kode akan dibuka publik saat paper dikirim (F10).

**16. Apa yang berbeda dari penelitian sebelumnya?**
Sejauh penelusuran kami, ini studi FloodNet pertama yang menggabungkan: banyak seed + uji berpasangan per foto di test
resmi, penguraian efek decoder vs encoder lewat model kontrol, dan analisis efisiensi. Studi terkendali yang paling
mirip (Applied Geomatics 2026) memakai data pertanian dan tidak menemukan perbedaan; kami menemukan perbedaan pada citra
banjir, dan bagian 4.6 paper membahas kenapa.

**17. Kenapa M3 lebih cepat dari M1 padahal GFLOPs-nya hampir sama?**
GFLOPs hanya menghitung jumlah operasi, bukan berapa banyak data yang dipindah di memori. Decoder U-Net mengolah peta
fitur beresolusi tinggi di beberapa tahap, yang membebani memori GPU. Ini dugaan kami dan **belum diuji** secara khusus.

---

*Glosarium singkat istilah lain ada di PRD §19. Angka di dokumen ini dibangun dari laporan dengan hash konfigurasi
yang tercatat di `results/report/RINGKASAN.md`.*
