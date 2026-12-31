<!-- Dibangun otomatis oleh `python scripts/build_penjelasan.py` dari `docs/penjelasan_sumber.md`. Jangan diedit langsung. -->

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
| M1 | U-Net + ResNet-34 | model utama 1 |
| M2 | DeepLabV3+ + ResNet-50 | model utama 2 |
| M3 | DeepLabV3+ + ResNet-34 | kontrol: encoder sama dengan M1, decoder sama dengan M2 |

---

## 1. Konsep dasar

### 1.1 Segmentasi semantik: biner vs multikelas

Bayangkan kita punya foto drone setelah banjir dan sekotak spidol warna. **Segmentasi semantik** berarti mewarnai
*setiap piksel* foto sesuai jenis bendanya: piksel jalan diwarnai abu-abu, piksel air biru muda, piksel pohon biru
tua, dan seterusnya. Hasilnya disebut **mask** atau peta segmentasi, ukurannya sama dengan foto.

- **Biner**: hanya dua spidol, misalnya "banjir" dan "bukan banjir". Cukup untuk peta genangan.
- **Multikelas**: banyak spidol. FloodNet punya 10 kelas, misalnya *Building Flooded*,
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

Untuk setiap piksel, model mengeluarkan 10 angka mentah yang disebut **logit**, satu per
kelas. Logit belum bisa dibaca sebagai peluang.

- **Softmax** mengubah ke-10 logit menjadi peluang yang jumlahnya 1. Analogi: sepuluh juri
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

Di M1, decoder punya lima tahap dengan lebar kanal 256, 128, 64, 32, 16.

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

Di M2 dan M3: output stride 16, laju ASPP
12, 24, 36 (bawaan pustaka smp; DeepLabV3 asli memakai 6, 12,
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
- Proyek ini memakai **CE + Dice** dengan bobot 1 : 1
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
| Akurasi piksel | piksel benar / semua piksel | bisa menipu: menebak semua piksel "Grass" sudah benar ±55% |
| Rerata akurasi kelas | rata-rata (TP / piksel label) per kelas | seberapa banyak piksel tiap kelas yang "ketemu" |

**mIoU adalah metrik utama** karena adil terhadap kelas kecil.

### 1.10 Confusion matrix

Tabel 10 × 10: **baris = label sebenarnya**, **kolom = tebakan
model**. Diagonal = benar. Sel di luar diagonal menunjukkan "kelas apa tertukar menjadi apa". Analogi: daftar absen
yang mencatat "murid A dipanggil dengan nama siapa". Kalau baris *Road Flooded* punya angka besar di kolom *Water*,
artinya jalan tergenang sering dikira air.

Di laporan, confusion matrix dinormalisasi **per baris** (persen), jadi setiap baris berjumlah 100%.

### 1.11 Ketidakseimbangan kelas

Di data uji, Grass menempati 55,1% piksel, sedangkan Vehicle hanya
0,17% dan Pool 0,19%. Model yang "malas" bisa
mendapat akurasi piksel tinggi hanya dengan sering menebak Grass. Penangkalnya di proyek ini: metrik mIoU, loss Dice,
dan analisis per kelas.

### 1.12 Train, validation, test, dan seed

- **Train** (1.445 foto): bahan belajar.
- **Validation** (450 foto): **ujian latihan**, dipakai untuk memilih epoch terbaik dan
  menghentikan pelatihan lebih awal (*early stopping*, sabar 20 epoch).
- **Test** (448 foto): **ujian akhir**, dibuka **sekali** di akhir. Kalau test dipakai
  untuk memilih apa pun, nilainya jadi bocoran soal dan tidak jujur lagi.
- **Seed** = angka awal pengacak (urutan foto, augmentasi, dropout). Seed berbeda → hasil sedikit berbeda. Kita memakai
  42, 43, 44 agar tahu seberapa "goyah" hasil bila pelatihan diulang. Analogi: menimbang tiga kali
  dan melaporkan rata-ratanya, bukan sekali saja.

### 1.13 Bootstrap dan selang kepercayaan (CI)

Data uji hanya 448 foto. Kalau fotonya sedikit berbeda, mIoU juga sedikit berubah.
**Bootstrap** menirukan hal ini: ambil acak 448 foto *dengan pengembalian* (foto yang
sama boleh terambil lebih dari sekali), hitung ulang mIoU, ulangi 2.000 kali.
**CI 95%** = rentang yang memuat 95% hasil tengah. Analogi: mengocok ulang soal ujian berkali-kali untuk melihat seberapa
stabil nilai seorang murid.

Semua model memakai **kocokan yang sama** (berpasangan), sehingga selisih antar-model juga punya CI.

### 1.14 Uji Wilcoxon, koreksi Holm, dan rank-biserial

- **Wilcoxon signed-rank (berpasangan)**: setiap foto uji dinilai oleh dua model. Untuk setiap foto dihitung selisihnya,
  lalu diuji apakah selisih itu **cenderung** positif atau negatif. Tidak perlu asumsi distribusi normal. Analogi: dua
  koki memasak menu yang sama untuk 448 tamu; setiap tamu memilih koki favoritnya, lalu kita cek apakah pilihan itu
  berat sebelah atau hanya kebetulan.
- **Nilai p**: peluang mendapat selisih sebesar ini **kalau sebenarnya kedua model sama saja**. Kecil (< α =
  0,05) → selisihnya kecil kemungkinannya kebetulan.
- **Koreksi Holm**: kita melakukan tiga perbandingan. Makin banyak uji, makin besar peluang satu "signifikan palsu".
  Holm menaikkan nilai p secara bertahap supaya peluang salah total tetap ≤ α. Analogi: kalau melempar dadu tiga kali,
  peluang dapat angka enam lebih besar daripada sekali, jadi syarat "menang" diperketat.
- **Rank-biserial r** (−1 sampai 1): seberapa **besar** efeknya, bukan hanya ada atau tidak. 0 = seimbang, 1 = semua foto
  memihak model B. **Signifikan belum tentu besar**, jadi selalu lihat Δ dan r.

### 1.15 Hal teknis lain yang sering ditanya

- **Augmentasi**: foto latih diubah acak (diperbesar/diperkecil 0,5–1,5×,
  dipotong 512×512, dibalik, diputar 90°, warna digeser, diburamkan)
  supaya model tidak menghafal. Mask ikut diubah **secara geometri**, tidak ikut diubah warnanya.
- **AdamW + warmup + cosine**: AdamW mengatur langkah belajar per bobot; *weight decay* menjaga bobot tidak membengkak.
  Laju belajar (lr 0,0003) dinaikkan perlahan selama 3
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
| F2 | Penulis mengunduh FloodNet ke `data/raw/`; cek data; cache | `floodnet check`, `floodnet cache` | Memastikan jumlah foto, ID kelas, rotasi EXIF; foto 4000×3000 (dan sebagian 4592×3072) diperkecil sekali ke 1024×768 |
| F3 | Loss, loop latih, evaluasi, uji cepat | `floodnet train`, `floodnet all --smoke` | Jalur lengkap diuji di data sintetis dulu |
| F4 | Statistik, efisiensi, laporan | `floodnet efficiency`, `floodnet report` | Rencana statistik ditulis sebelum training; aturan jawaban H1–H5 ditulis setelah training, sebelum test dilihat |
| F5 | Training 9 run di GPU (latar, bisa dilanjutkan) | `scripts\train_windows.ps1 start` | Total ±18 jam GPU |
| F6 | Evaluasi test **sekali**, laporan, analisis kasus gagal | `floodnet evaluate`, `floodnet report` | Hasil akhir yang jujur |
| F7 | Kajian pustaka, verifikasi referensi | `scripts\verify_references.py` | Rujukan dicek via Crossref; klaim dicocokkan dengan isi paper |
| F8 | Naskah paper Inggris + draf Indonesia | `scripts\build_paper.py` | Angka di naskah diisi otomatis dari laporan |
| F9 | Dokumen ini | `scripts\build_penjelasan.py` | Bahan belajar & presentasi |
| F10 | Rilis repo publik | README final | Orang lain bisa mengulang |

Aliran datanya:

```
data/raw (foto 4000×3000 / 4592×3072 + mask)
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
  `ignore_index` (255) sehingga piksel tambahan **tidak dihitung** di loss maupun metrik.
- `random_crop`: memotong kotak 512×512 di posisi acak.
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

Validasi dan test memakai `EvalTransform`: foto utuh 1024×768,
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
9. Dice per kelas; `dice_smooth` (1) mencegah pembagian nol.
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
- Kalau 20 epoch berturut-turut tidak membaik, pelatihan berhenti (*early
  stopping*). Kalau tidak, berhenti di epoch 100.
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
  per foto sesuai bobotnya, untuk **semua** resampel sekaligus. Ini jauh lebih cepat daripada 2.000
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
- Dengan ≤ 50 pasangan tanpa nilai kembar dipakai p eksak; di proyek ini 448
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
| G4 `G4_confusion.png` | Confusion matrix per model (% per baris, jumlah piksel 3 seed) | Diagonal gelap = bagus. Kotak gelap di luar diagonal = kelas tertukar |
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
| M1 | 65,67 ± 1,08 | 63,92–67,51 | 76,09 | 88,96 | 76,71 |
| M2 | 70,31 ± 1,08 | 67,63–72,89 | 81,45 | 90,11 | 83,38 |
| M3 (kontrol) | 69,15 ± 1,20 | 66,62–71,71 | 80,40 | 89,47 | 82,68 |

**Jawaban:** M2 (DeepLabV3+ ResNet-50) paling baik dengan mIoU test 70,31%, M1 (U-Net ResNet-34)
65,67%. Urutannya sama di semua metrik. Simpangan baku antar-seed hanya sekitar 1 poin, jadi
hasilnya stabil. mIoU test sekitar 2,8–3,1 poin di bawah mIoU val
terbaik, dengan urutan model yang sama, artinya pemilihan checkpoint dari val tidak menyesatkan.

### RQ2: Apakah perbedaannya signifikan secara statistik?

**Ya.** M2 − M1 = +4,63 poin (CI 95% +2,78 hingga
+6,50). M2 lebih baik pada 330 dari 448 foto
test, M1 lebih baik pada 111 foto, dan 7 seri. p Holm < 0,001,
ukuran efek r = 0,60 (besar). **H1 didukung.**

Catatan: uji ini menggeneralisasi atas **foto test** (jaringan dianggap tetap). Bila 3 seed tiap model juga diambil ulang
(bootstrap hierarkis, eksploratif), CI M2 − M1 melebar menjadi +2,34 s.d.
+7,12 poin, tetapi tetap tidak memuat nol.

### RQ3: Berapa bagian dari decoder dan berapa dari encoder?

| Perbandingan | Arti | Δ mIoU (poin) | CI 95% | r | p Holm |
|---|---|---|---|---|---|
| M3 − M1 | efek **head DeepLabV3+** (bobot encoder sama ResNet-34) | +3,48 | +1,76 s.d. +5,27 | 0,49 | < 0,001 |
| M2 − M3 | efek **encoder** (head sama DeepLabV3+) | +1,15 | +0,49 s.d. +1,82 | 0,23 | < 0,001 |
| M2 − M1 | total | +4,63 | +2,78 s.d. +6,50 | 0,60 | < 0,001 |

**Jawaban:** pada jalur M1 → M3 → M2, sekitar **75%** keunggulan M2 berasal dari **head
DeepLabV3+** dan sekitar **25%** dari **encoder**. Atas foto test keduanya signifikan, tetapi efek
encoder kecil (r = 0,23). **H2 didukung** menurut aturannya, tetapi karena efek head positif,
H2 sama saja dengan "efek encoder positif", jadi yang informatif adalah uraiannya.

Tiga catatan penting (semuanya eksploratif, dibuat setelah test dilihat dan setelah review):

1. **"Head", bukan hanya "decoder".** Supaya output stride 16, tahap terakhir ResNet di DeepLabV3+ memakai konvolusi
   berdilatasi, jadi M3 − M1 mengganti seluruh paket DeepLabV3+ (output stride, ASPP, satu skip). Penguraian juga
   hanya lewat satu jalur karena U-Net + ResNet-50 tidak dilatih; interaksi decoder × encoder tidak terukur.
2. **Tiga seed belum cukup untuk efek encoder.** Bootstrap hierarkis (foto + seed): head
   +1,25 s.d. +5,93 poin (jelas positif), encoder
   −0,56 s.d. +3,20 poin (memuat nol).
3. **Aturan kelas per foto berpengaruh.** mIoU per foto = rerata IoU atas kelas yang ada di label **atau** prediksi
   (kelas "palsu" yang diprediksi tapi tidak ada = IoU 0). Bila dihitung hanya atas kelas di label, M3 − M1 tidak lagi
   signifikan (p = 0,885): pada foto biasa, keunggulan head terutama karena lebih jarang
   menebak kelas yang tidak ada (M1 rata-rata 287 foto, M3
   230 foto).

**Catatan jujur (analisis eksploratif, dibuat setelah hasil test terlihat):** kelas Background labelnya bising (saat
cek data, sebagian wilayah berlabel Background tampak seperti air banjir; belum diaudit sistematis). Tanpa Background, mIoU 9 kelas = M1 72,45%, M2 74,50%, M3
73,83%, sehingga selisih M2 − M1 turun dari 4,63 menjadi 2,06 poin.
Jadi **lebih dari separuh** (56%) keunggulan M2 terkait dengan kelas yang labelnya tidak andal;
sisanya terutama dari Water dan Road Flooded. Ketiga uji per foto tetap signifikan tanpa Background.

### RQ4: Kelas mana yang paling sulit dan kesalahan apa yang paling sering?

IoU kelas tersulit (M1 / M2 / M3, %):

| Kelas | M1 | M2 | M3 |
|---|---|---|---|
| Background | 4,7 | 32,5 | 27,1 |
| Road Flooded | 53,8 | 63,3 | 62,0 |
| Vehicle | 59,7 | 62,0 | 60,0 |
| Pool | 67,2 | 66,1 | 66,1 |
| Grass (pembanding: paling mudah) | 86,9 | 88,0 | 86,8 |

Kesalahan yang paling sering:

- **Background → Water**: M1 49%, M2 23%, M3
  23% piksel Background ditebak Water. Banyak yang sebenarnya **masuk akal**, karena
  sebagian label Background memang air banjir.
- **Road Flooded → Water** (M1): 19%. Jalan tergenang memang tampak seperti air.
- **Pool → Grass**: M1 18%, M2 16%, M3 17%.
  Kolam kecil dikelilingi rumput dan mudah "tertelan".
- **Tergenang ↔ tidak tergenang** ternyata jarang: hanya 2,4% (M1), 1,8% (M2), dan
  2,0% (M3) piksel tergenang ditebak tidak tergenang.

**H3 sebagian:** dugaan bahwa U-Net lebih baik di objek kecil hanya benar untuk Pool
(−1,2 poin untuk M2 − M1), tidak untuk Vehicle (+2,3).
**H4 sebagian:** Road Flooded, Vehicle, dan Pool memang termasuk tersulit, tetapi Building Flooded tidak.

Kasus gagal (G8/T5) menunjukkan pola berulang: semak rapat dilabel Grass tetapi ditebak Tree (FloodNet tidak punya kelas
semak), tanah berlumpur mirip air, air banjir dilabel Background, dan satu foto yang hampir seluruhnya dilabel Water
padahal sebagian rumput. **Sebagian "kesalahan model" sebenarnya kesalahan label.**

### RQ5: Bagaimana kompromi akurasi dan kecepatan?

| Model | Parameter (juta) | GFLOPs | Latensi GPU (ms) | Citra/detik GPU | Latensi CPU (ms) | mIoU (%) |
|---|---|---|---|---|---|---|
| M1 | 24,44 | 189,6 | 23,1 | 43 | 559 | 65,67 |
| M2 | 26,68 | 219,6 | 25,3 | 40 | 887 | 70,31 |
| M3 | 22,44 | 189,4 | 15,7 | 64 | 535 | 69,15 |

Diukur pada NVIDIA GeForce RTX 4050 Laptop GPU (GPU, presisi campuran) dan 13th Gen Intel(R) Core(TM) i7-13650HX (14 thread CPU), satu foto
1024×768, median dari 30 ulangan.

**Jawaban:**

- M2 paling akurat tetapi paling berat: dibanding M1, parameternya 1,09×, GFLOPs-nya
  1,16×, 1,10× lebih lambat di GPU, dan
  1,59× lebih lambat di CPU. **H5 didukung.**
- **M3 adalah kompromi terbaik**: mIoU hanya 1,15 poin di bawah M2, tetapi paling cepat di GPU
  (15,7 ms). Walaupun GFLOPs-nya hampir sama dengan M1, M3 lebih cepat; dugaannya decoder U-Net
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
encoder dengan M1 dan decoder dengan M2, sehingga selisihnya bisa diurai: decoder sekitar 75%,
encoder sekitar 25%.

**4. Kenapa tiga seed? Kenapa tidak satu saja?**
Hasil deep learning berubah kalau pengacakannya berbeda. Dengan satu run, selisih kecil bisa saja kebetulan. Tiga seed
menunjukkan simpangan baku sekitar 1 poin, jauh lebih kecil dari selisih M2 − M1 (4,63 poin).

**5. Apakah data test pernah dipakai untuk memilih sesuatu?**
Tidak. Epoch terbaik dan early stopping memakai data validation. Test dievaluasi **sekali** setelah 9 run selesai.
Hipotesis dan rencana statistik ditulis sebelum training (commit 585d596); aturan jawaban H1–H5 ditulis setelah
training tetapi **sebelum** test dilihat (commit e3c0fd1). Karena tidak didaftarkan ke registri luar, kami tidak
menyebutnya "pre-registered".

**6. mIoU terbaik 70% kelihatannya lebih rendah dari paper lain yang sampai 80%-an. Kenapa?**
Protokolnya berbeda: banyak paper memakai 9 kelas (tanpa Background), pembagian data sendiri, ukuran input lain, dan
melaporkan skor **validasi** dari satu run. Kami memakai 10 kelas, **test resmi**, dan 3 seed. Tanpa Background, mIoU M2
menjadi 74,50%. Tabel T7 menuliskan perbedaan protokolnya per baris.

**7. Kenapa IoU Background M1 sangat rendah (4,7%)?**
Sebagian wilayah berlabel Background tampak seperti air banjir, dan M1 sering menebaknya Water
(49%). Tetapi M1 juga menebaknya Grass (36%), yang tidak bisa
dijelaskan oleh derau label. Karena label belum diaudit, kami **tidak tahu** berapa bagian rendahnya IoU ini yang
karena derau label. Label resmi tidak diubah agar sebanding dengan literatur.

**8. Kalau Background bermasalah, apakah kesimpulannya masih berlaku?**
Masih, tetapi lebih lemah: tanpa Background, M2 tetap lebih baik dari M1 sebesar 2,06 poin (bukan
4,63). Analisis ini kami tandai eksploratif karena dibuat setelah melihat hasil test.

**9. Apa arti "signifikan" di sini?**
Selisih per foto antara dua model kecil kemungkinannya terjadi kebetulan (p Holm < 0,05).
Signifikan **tidak** berarti besar, jadi kami juga melaporkan Δ, CI, dan ukuran efek r.

**10. Kenapa pakai Wilcoxon, bukan uji t?**
Selisih mIoU per foto tidak dijamin berdistribusi normal (ada foto yang sangat mudah dan sangat sulit). Wilcoxon hanya
memakai peringkat sehingga lebih aman. Datanya berpasangan karena foto yang sama dinilai oleh kedua model.

**11. Kenapa pakai loss CE + Dice?**
CE stabil dan menilai setiap piksel, tetapi didominasi kelas besar. Dice memberi bobot sama ke setiap kelas sehingga
kelas kecil seperti Vehicle dan Pool tidak diabaikan. Gabungan keduanya umum dipakai untuk data timpang.

**12. Kenapa fotonya diperkecil ke 1024×768?**
Foto asli 4000 × 3000 (1.991 foto) dan 4592 × 3072 (352
foto) terlalu besar untuk GPU 6 GB dan lambat dibaca. Evaluasi utama pada ukuran ini terhadap mask yang diperkecil
dengan *nearest*. Pengecekan eksploratif: prediksi tersimpan dinilai ulang pada mask asli, mIoU berubah paling banyak
0,23 poin dan selisih antarmodel nyaris sama (M2 − M1
+4,56 poin).

**13. Model mana yang Anda sarankan untuk dipakai di lapangan?**
M3 (DeepLabV3+ ResNet-34): akurasinya hampir sama dengan M2 dan paling cepat di GPU (64 citra/detik).
Kalau waktu tidak penting, M2 paling akurat.

**14. Apa keterbatasan terbesar penelitian ini?**
(1) Label resmi bising, terutama Background, dan belum diaudit; (2) hanya satu kejadian banjir (Badai Harvey), dan
pembagian resmi per frame sehingga frame tetangga satu penerbangan bisa ada di train dan test; (3) hanya dua decoder
dan dua encoder (tanpa U-Net + ResNet-50), satu loss, hiperparameter tidak disetel per model, batch 4 untuk BatchNorm;
(4) laju ASPP bawaan (12/24/36) membuat cabang laju 36 tidak aktif saat training dengan potongan
512; (5) tiga seed belum cukup untuk memisahkan efek encoder dari variasi training;
(6) latensi diukur di satu laptop.

**15. Bagaimana orang lain bisa mengulang hasil ini?**
Semua angka ada di `configs/`, seed tetap, augmentasi ditentukan oleh (seed, epoch, indeks foto), dan setiap run
mencatat sidik jari konfigurasi serta versi perangkat lunak. Laporan, naskah, dan dokumen ini dibangun ulang otomatis
dari hasil mentah. Kode akan dibuka publik saat paper dikirim (F10).

**16. Apa yang berbeda dari penelitian sebelumnya?**
Sejauh penelusuran kami, ini studi FloodNet pertama yang menggabungkan: banyak seed + uji berpasangan per foto di test
resmi, penguraian efek head vs encoder lewat model kontrol, dan analisis efisiensi. **Kebaruannya ada di gabungannya**, karena
tiap unsurnya sudah pernah ada di FloodNet secara terpisah: Wu & Tao (2026) memakai tiga seed, Preetha dkk. (2026) memakai uji
Wilcoxon (di validasi, dengan angka pembanding dari paper lain), dan Aydin dkk. (2026) melatih tiga konfigurasi yang sama dengan
M1, M2, dan M3 (split acak, tanpa seed ganda atau uji statistik). Hasil Aydin searah dengan kita soal head (68,87% vs 54,99%)
tetapi berlawanan soal encoder (ResNet-50 lebih rendah 4,41 poin), dan ini mendukung kesimpulan bahwa efek encoder tidak kokoh.
Studi terkendali yang paling
mirip (Applied Geomatics 2026) memakai data pertanian dan tidak menemukan perbedaan; kami menemukan perbedaan pada citra
banjir, dan bagian 4.7 paper membahas kenapa.

**17. Kenapa M3 lebih cepat dari M1 padahal GFLOPs-nya hampir sama?**
Kesamaan GFLOPs itu kebetulan. Profil eksploratif memisahkan encoder dan decoder: encoder berdilatasi M3 justru lebih
berat (175 vs 115 GFLOPs), tetapi head DeepLabV3+ jauh lebih
ringan (14 vs 75 GFLOPs). Decoder U-Net memakan
61% waktu M1 padahal hanya 39% GFLOPs-nya, karena
tahap akhirnya menjalankan konvolusi sempit di resolusi tinggi (dibatasi memori, bukan hitungan).

**18. Seorang reviewer bilang laju ASPP 12/24/36 salah untuk potongan 512. Benar?**
Benar, dan efeknya kami ukur. Dengan potongan 512 dan output stride 16, peta fitur saat training
hanya 32×32, jadi semua tap luar-pusat cabang laju
36 jatuh di padding nol dan bobotnya tidak pernah terlatih. Menolkan bobot itu menaikkan mIoU
val M2 0,05–0,14 poin dan M3
0,23–0,29 poin. Artinya konfigurasi ini sedikit
merugikan DeepLabV3+, jadi efek head kami justru konservatif; tidak ada run ulang karena keputusan §17 dikunci.

**19. Apakah frame tetangga di train dan test membuat hasilnya bocor?**
349 dari 448 foto test punya frame tetangga di train.
Tetapi foto-foto itu justru skornya **lebih rendah** (M2 66,0% vs
68,8%). Membuang 13 foto yang hampir
duplikat (hash persepsi) tidak mengubah kesimpulan. Yang jujur: angka mIoU absolut berlaku untuk satu kejadian banjir.

**20. Kenapa p-value ditulis "< 0,001", bukan angka persisnya?**
Itu konvensi pelaporan APA. p sekecil 10⁻²⁷ dari pendekatan normal tidak bermakna presisinya; ukuran efek (r) dan CI
lebih informatif dan keduanya dilaporkan lengkap.

**21. Kenapa batch hanya 4? Bukankah BatchNorm butuh batch besar?**
GPU 6 GB tidak muat lebih. BatchNorm dengan batch kecil memang bisa bising, dan ini disebut sebagai keterbatasan.
Ketiga model memakai batch yang sama, jadi perbandingannya tetap setara.

---

*Glosarium singkat istilah lain ada di PRD §19. Angka di dokumen ini dibangun dari laporan dengan hash konfigurasi
yang tercatat di `results/report/RINGKASAN.md`.*
