# Ringkasan Data FloodNet (Fase 2)

> Dibuat otomatis oleh `floodnet check`. Jangan diedit manual; jalankan ulang perintahnya.
> Waktu: 2026-12-14T15:27:31+07:00 · hash konfigurasi `8905d358f397`

## 1. Jumlah pasangan per split

| Split | Foto | Mask | Valid | Diharapkan (README) | Selisih |
|---|---:|---:|---:|---:|---:|
| train | 1445 | 1445 | 1445 | 1445 | +0 |
| val | 450 | 450 | 450 | 450 | +0 |
| test | 448 | 448 | 448 | 448 | +0 |

## 2. Pasangan yang dikeluarkan

Tidak ada. Semua foto punya mask, keduanya terbaca, dan ukurannya sama (setelah rotasi EXIF).

## 3. Nilai piksel di mask label (seluruh split, resolusi asli)

| Nilai | Jumlah piksel |
|---:|---:|
| 0 | 553,694,755 |
| 1 | 531,824,546 |
| 2 | 916,732,387 |
| 3 | 856,221,148 |
| 4 | 1,613,072,447 |
| 5 | 3,207,307,900 |
| 6 | 5,126,886,702 |
| 7 | 51,550,058 |
| 8 | 58,288,146 |
| 9 | 15,941,953,559 |

Semua nilai termasuk ID kelas di `configs/classes.yaml`; tidak ada nilai asing.

## 4. Verifikasi ID kelas: ID → warna → nama

ID dari mask label; warna dari mask berwarna resmi (1024×1024; mask label diperkecil *nearest* agar sejajar); nama dari palet resmi `ColorPalette-Values.xlsx`. Setiap foto memilih warna yang paling banyak menutupi piksel ber-ID itu; bukti **kuat** bila warna pemenang dipilih > 50% foto dan ada di palet.

| ID | Warna pemenang | Suara foto | Piksel sewarna | Foto | 3 warna teratas (jumlah foto) | Nama di palet | Kelas | Bukti | Catatan |
|---:|---|---:|---:|---:|---|---|---|---|---|
| 0 | (0, 163, 255) | 47.09% | 46.62% | 172 | (0, 163, 255)×81; (0, 0, 0)×43; (160, 150, 20)×27 | - | Background | lemah | warna pemenang hanya dipilih 47% foto; warna pemenang (0, 163, 255) tidak ada di palet resmi |
| 1 | (255, 0, 0) | 80.41% | 47.69% | 245 | (255, 0, 0)×197; (61, 230, 250)×20; (4, 250, 7)×14 | building flooded | Building Flooded | kuat | - |
| 2 | (180, 120, 120) | 94.55% | 94.88% | 880 | (180, 120, 120)×832; (4, 250, 7)×26; (0, 82, 255)×11 | building non flooded | Building Non-Flooded | kuat | - |
| 3 | (160, 150, 20) | 84.09% | 70.86% | 264 | (160, 150, 20)×222; (0, 82, 255)×31; (4, 250, 7)×6 | road flooded | Road Flooded | kuat | - |
| 4 | (140, 140, 140) | 96.77% | 97.06% | 1175 | (140, 140, 140)×1137; (4, 250, 7)×27; (0, 82, 255)×3 | road non flooded | Road Non-Flooded | kuat | - |
| 5 | (61, 230, 250) | 96.41% | 95.64% | 1059 | (61, 230, 250)×1021; (4, 250, 7)×15; (160, 150, 20)×11 | water | Water | kuat | - |
| 6 | (0, 82, 255) | 96.71% | 92.01% | 1882 | (0, 82, 255)×1820; (4, 250, 7)×22; (160, 150, 20)×16 | tree | Tree | kuat | - |
| 7 | (255, 0, 245) | 70.85% | 66.92% | 813 | (255, 0, 245)×576; (255, 0, 0)×95; (4, 250, 7)×52 | vehicle | Vehicle | kuat | - |
| 8 | (255, 235, 0) | 67.23% | 75.26% | 531 | (255, 235, 0)×357; (4, 250, 7)×69; (61, 230, 250)×35 | pool | Pool | kuat | - |
| 9 | (4, 250, 7) | 99.31% | 97.82% | 2161 | (4, 250, 7)×2146; (255, 0, 0)×8; (0, 82, 255)×4 | grass | Grass | kuat | - |

**Rantai bukti konsisten**: setiap nilai piksel menunjuk tepat satu kelas dan tidak ada bukti yang bertentangan. ID berbukti *lemah* dijelaskan di kolom catatan.
Status `configs/classes.yaml`: TERVERIFIKASI — Fase 2 (14 Des 2026): nilai piksel mask = {0..9}; ID 1-9 berbukti kuat (warna mayoritas di mask berwarna resmi = palet resmi); ID 0 = Background lewat eliminasi + catatan versi dataset (bukti warna lemah). Lihat results/data/RINGKASAN_DATA.md bagian 4..

## 5. Duplikat antar-split (hash persepsi)

Ambang: beda ≤ 4 bit dari 64 bit. Ditemukan 7 pasangan (1 identik secara visual, 0 berkas identik). Dilaporkan saja; split resmi tidak diubah (K7).

| Split A | Stem A | Split B | Stem B | Beda bit | Berkas sama |
|---|---|---|---|---:|---|
| train | 6332 | val | 6331 | 0 | tidak |
| train | 6332 | val | 6333 | 4 | tidak |
| train | 6783 | val | 6782 | 4 | tidak |
| train | 6787 | test | 6786 | 2 | tidak |
| train | 7096 | val | 7095 | 4 | tidak |
| train | 9343 | test | 9344 | 4 | tidak |
| val | 7084 | test | 7085 | 4 | tidak |

## 6. Orientasi EXIF dan kesejajaran foto–mask

Skor kesejajaran = variasi warna foto di dalam kelas / variasi total (kecil = mask pas dengan foto). Dibandingkan antara foto apa adanya dan foto diputar 180°; beda relatif ≥ 10% dianggap jelas.

| Tag EXIF Orientation | Foto | Lebih sejajar apa adanya | Lebih sejajar diputar 180° | Ragu |
|---|---:|---:|---:|---:|
| 1 | 2286 | 1892 | 2 | 270 |
| 3 | 57 | 2 | 47 | 8 |

Aturan proyek: foto selalu dibaca **dengan rotasi EXIF diterapkan** (`floodnet_seg.data.imageio.read_rgb_oriented`), karena pada data FloodNet mask sejajar dengan foto setelah rotasi itu. Skor otomatis bisa keliru pada foto yang didominasi satu permukaan seragam (mis. air); kasus yang bertentangan dengan aturan ini diperiksa dengan mata (lihat overlay).

## 7. Distribusi kelas (ketidakseimbangan kelas)

Porsi piksel = bagian dari seluruh piksel split. Porsi foto = bagian foto yang memuat kelas itu.

| Kelas | % piksel train | % piksel val | % piksel test | % foto train | % foto val | % foto test |
|---|---:|---:|---:|---:|---:|---:|
| Background | 1.74% | 2.28% | 2.14% | 6.78% | 7.56% | 8.93% |
| Building Flooded | 1.79% | 1.99% | 1.87% | 10.31% | 10.89% | 10.49% |
| Building Non-Flooded | 3.22% | 2.83% | 3.39% | 37.37% | 37.11% | 38.62% |
| Road Flooded | 3.14% | 2.84% | 2.53% | 11.21% | 11.78% | 10.94% |
| Road Non-Flooded | 5.43% | 5.79% | 5.90% | 49.20% | 51.11% | 52.23% |
| Water | 11.12% | 11.29% | 10.91% | 46.23% | 46.22% | 40.85% |
| Tree | 17.46% | 18.66% | 17.84% | 80.00% | 80.44% | 81.25% |
| Vehicle | 0.18% | 0.18% | 0.17% | 34.33% | 33.56% | 37.05% |
| Pool | 0.21% | 0.19% | 0.19% | 22.91% | 23.11% | 21.43% |
| Grass | 55.71% | 53.94% | 55.05% | 92.11% | 92.44% | 92.41% |

## 8. Contoh overlay (periksa dengan mata)

Kiri: foto (rotasi EXIF diterapkan). Kanan: foto + warna kelas. Mask harus pas dengan objek.
- `overlays/acak_train_7055.jpg`
- `overlays/acak_train_7798.jpg`
- `overlays/acak_train_8108.jpg`
- `overlays/acak_train_8822.jpg`
- `overlays/acak_val_6355.jpg`
- `overlays/acak_val_6801.jpg`
- `overlays/acak_val_8124.jpg`
- `overlays/acak_val_8591.jpg`
- `overlays/acak_test_7985.jpg`
- `overlays/acak_test_8183.jpg`
- `overlays/acak_test_8376.jpg`
- `overlays/acak_test_9889.jpg`
- `overlays/exif_train_6597.jpg`
- `overlays/exif_train_7452.jpg`
- `overlays/exif_val_7338.jpg`
- `overlays/exif_val_7578.jpg`

## Langkah berikutnya

Data siap. Lanjut `floodnet cache`.
