# FloodNet-Segmentation (`floodnet-seg`)

Segmentasi semantik **multikelas (10 kelas)** citra drone pascabanjir pada dataset
**FloodNet-Supervised v1.0**. Membandingkan:

| ID | Model | Encoder | Peran |
|---|---|---|---|
| M1 | U-Net | ResNet-34 (ImageNet) | Model utama 1 |
| M2 | DeepLabV3+ | ResNet-50 (ImageNet) | Model utama 2 |
| M3 | DeepLabV3+ | ResNet-34 (ImageNet) | Kontrol encoder |

Loss Cross Entropy + Dice, AdamW, 3 seed per model, split resmi train/val/test.
Spesifikasi lengkap: [`docs/PRD.md`](docs/PRD.md). Aturan kerja: [`CLAUDE.md`](CLAUDE.md).

> Status: **Fase 9 selesai** (training, hasil test, kajian pustaka, naskah paper, bahan belajar). README final ditulis di Fase 10.

## Pemasangan

Butuh Python ≥ 3.11 (dikembangkan dengan 3.13.7).

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
# GPU NVIDIA: PyTorch build CUDA
pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
pip install -e .
```

Mac (Apple Silicon) / CPU: sama, tetapi pasang PyTorch tanpa `--index-url`
(`pip install torch==2.14.1 torchvision==0.29.1`) dan aktifkan venv dengan `source .venv/bin/activate`.

Periksa: `pytest` lalu `floodnet config`.

## Data

Unduh FloodNet-Supervised v1.0 dari tautan Dropbox di
<https://github.com/BinaLab/FloodNet-Supervised_v1.0>, lalu ekstrak sehingga strukturnya:

```
data/FloodNet/FloodNet-Supervised_v1.0/
├── train/train-org-img/*.jpg     train/train-label-img/*_lab.png
├── val/val-org-img/*.jpg         val/val-label-img/*_lab.png
└── test/test-org-img/*.jpg       test/test-label-img/*_lab.png
```

Lokasi diatur di `configs/base.yaml` (`paths.raw_root`). Folder `data/` tidak di-commit.

Dataset: lisensi Community Data License Agreement – Permissive 1.0. Sitasi:
M. Rahnemoonfar, T. Chowdhury, A. Sarkar, D. Varshney, M. Yari, R. R. Murphy, "FloodNet: A High Resolution
Aerial Imagery Dataset for Post Flood Scene Understanding," *IEEE Access*, vol. 9, pp. 89644–89654, 2021,
doi: 10.1109/ACCESS.2021.3090981.

## Hasil yang disertakan

| Folder | Isi |
|---|---|
| `results/splits/`, `results/data/` | Daftar pembagian data dan ringkasan pemeriksaan dataset |
| `results/runs/<model>/seed<n>/` | Per run: `run_info.json` (pengaturan, versi, perangkat), `history.csv` (per epoch), metrik dan confusion matrix test |
| `results/efficiency/`, `results/exploratory/` | Ukuran model, latensi, dan analisis tambahan |
| `results/report/` | Tabel T0–T7, grafik G2–G8, `RINGKASAN.md` |

Tidak disertakan karena besar: dataset, cache, checkpoint (`best.pt`, ±884 MB untuk 9 run), dan gambar prediksi.

## Perintah

| Perintah | Fungsi | Tersedia |
|---|---|---|
| `floodnet config` | Muat & validasi `configs/`, tampilkan ringkasan dan hash | F1 ✅ |
| `floodnet check` | Integritas data, verifikasi ID kelas dari mask, statistik kelas, daftar split | F2 ✅ |
| `floodnet cache` | Perkecil 4000×3000 / 4592×3072 → 1024×768 (sekali) | F2 ✅ |
| `floodnet train --model m1_unet_r34 --seed 42` | Latih satu run (`--all` = 9 run); otomatis melanjutkan run yang terputus | F3 ✅ |
| `floodnet status` | Run mana yang sudah selesai | F3 ✅ |
| `floodnet evaluate` | Metrik test dari checkpoint terbaik (val), sekali per run, setelah semua run selesai (`--partial` untuk pengecualian) | F3 ✅ |
| `floodnet efficiency` | Parameter, GFLOPs, latensi GPU & CPU (bobot acak, masukan nol; tanpa data test) → `results/efficiency/` | F4 ✅ |
| `floodnet report` | Bangun ulang tabel T0–T7, uji statistik, grafik G2–G8, jawaban H1–H5 → `results/report/RINGKASAN.md`; sebelum `evaluate` hanya bagian latih, data, efisiensi | F4 ✅ |
| `floodnet all --smoke` | Uji jalur cepat pada data sintetis (latih → evaluasi → efisiensi → laporan) → `results_smoke/` | F3 ✅, F4 ✅ |

## Training panjang di Windows (F5)

Jalankan dari PowerShell biasa di akar proyek. Proses berjalan di latar, jadi terminal boleh ditutup:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\train_windows.ps1 start    # mulai / lanjutkan 9 run
powershell -ExecutionPolicy Bypass -File scripts\train_windows.ps1 status   # kemajuan, GPU, memori, log terakhir
powershell -ExecutionPolicy Bypass -File scripts\train_windows.ps1 log      # ikuti log (Ctrl+C = berhenti menonton saja)
powershell -ExecutionPolicy Bypass -File scripts\train_windows.ps1 stop     # hentikan; `start` lagi melanjutkan dari last.pt
```

- `start` hanya melatih (`floodnet train --all`). Data test belum disentuh; `floodnet evaluate` dijalankan terpisah.
- Selama training, proses meminta Windows tidak tidur karena idle. Layar boleh mati, tetapi menutup lid tetap
  membuat laptop tidur (tergantung pengaturan daya Anda).
- Log ada di `logs/train_<waktu>.log`. Peringatan PyTorch masuk ke `.err.log`.
- Di Linux/Mac: `nohup floodnet train --all > logs/train.log 2>&1 &`.

## Referensi paper (F7)

```powershell
python scripts\verify_references.py              # Crossref -> docs/paper/CEK_REFERENSI.md
python scripts\verify_references.py --abstract khan   # abstrak (cache) untuk mengecek klaim
```

Daftar kurasi di `docs/paper/referensi.yaml`, aturan template di `configs/paper.yaml`, ringkasan di [`docs/KAJIAN_PUSTAKA.md`](docs/KAJIAN_PUSTAKA.md).

## Naskah paper (F8)

```powershell
python scripts\analisis_eksploratif.py         # analisis eksploratif pasca-review (sekali, ±GPU) -> results/exploratory/eksploratif.json
python scripts\analisis_eksploratif.py --no-gpu   # ulang bagian CPU saja, bagian GPU dipakai dari hasil lama
python scripts\build_paper.py                   # docx Inggris + Indonesia (gaya AICT + salinan tabel hitam-putih *_bw) -> results/paper/
python scripts\build_paper.py --lang en --reuse-figures   # cepat: pakai gambar yang sudah ada
```

Teks sumber ada di `docs/paper/naskah_en.md` dan `naskah_id.md`. Angkanya berupa placeholder `{{KUNCI|format}}`
yang diisi dari tabel `floodnet report`, sitasinya `[@kunci]` dinomori otomatis (IEEE), dan gambar/tabel dibuat
ulang dari hasil. Docx disusun di atas template AICT tanpa pustaka tambahan, lalu dicek terhadap aturan template;
hasil ceknya ada di [`docs/paper/CEK_NASKAH.md`](docs/paper/CEK_NASKAH.md). Nama penulis, afiliasi, dan e-mail diisi di
`docs/paper/penulis.local.yaml` (kunci `authors`, `affiliations`, `contact`); berkas ini **tidak di-commit** dan
menimpa placeholder di front matter. Angka analisis eksploratif pasca-review (bootstrap hierarkis, aturan kelas per
foto, tanpa Background, hampir-duplikat, resolusi asli, cabang ASPP, profil latensi; PRD §20 v2.0) masuk sebagai
fakta `E.*` dari `results/exploratory/eksploratif.json` (ringkasan: `results/exploratory/EKSPLORATIF.md`).

## Bahan belajar & presentasi (F9)

[`docs/PENJELASAN.md`](docs/PENJELASAN.md): konsep (U-Net, DeepLabV3+, loss, metrik, statistik) dengan analogi, alur
proyek, kode inti baris demi baris, cara membaca tabel/grafik, jawaban RQ1–RQ5, dan tanya-jawab presentasi. Angkanya
diisi dari laporan; ubah teksnya di `docs/penjelasan_sumber.md`, lalu:

```powershell
python scripts\build_penjelasan.py
```

## Struktur

```
configs/            semua angka proyek (base.yaml, classes.yaml, models/*.yaml, paper.yaml)
src/floodnet_seg/   kode paket (config.py, cli.py, data/, models/, training/, evaluation/, reporting/, paper/, utils/)
scripts/            training latar Windows, verifikasi referensi, pembangun naskah & penjelasan
tests/              pytest
docs/               PRD.md, PENJELASAN.md, KAJIAN_PUSTAKA.md, paper/
data/, results/     tidak di-commit
```
