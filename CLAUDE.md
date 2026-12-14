# CLAUDE.md

Konteks permanen untuk Claude Code. Spesifikasi lengkap: `docs/PRD.md` — baca bagian fase yang dikerjakan sebelum mulai.

## Proyek

Segmentasi semantik **multikelas (10 kelas)** citra drone pascabanjir pada dataset **FloodNet-Supervised v1.0**.
Membandingkan **M1 U-Net + ResNet-34** vs **M2 DeepLabV3+ + ResNet-50** (ImageNet), ditambah **M3 DeepLabV3+ + ResNet-34**
sebagai kontrol encoder. Loss Cross Entropy + Dice, AdamW, 3 seed per model, split resmi train/val/test.
Luaran: kode reprodusibel, hasil + uji statistik, naskah paper template AICT (Inggris + draf Indonesia), bahan presentasi.

Penulis adalah mahasiswa yang ingin **belajar**: sebelum tiap fase jelaskan apa dan kenapa dalam bahasa Indonesia sederhana.

## Aturan keras

1. Semua angka (seed, ukuran, hiperparameter, ID kelas) hanya dari `configs/`. Tidak ada angka ajaib di kode.
2. Data **test** tidak pernah dipakai untuk memilih epoch, hiperparameter, atau ambang. Pemilihan hanya dari val.
3. ID kelas di mask **diverifikasi dari data** (README hanya memberi daftar bernomor 1–10). Bila ada nilai asing:
   berhenti dan tanya penulis.
4. Keputusan PRD §17 tidak diubah setelah melihat hasil test; perubahan dicatat di PRD §20.
5. Jangan commit `data/`, checkpoint (`*.pt`), atau hasil mentah besar. Jangan unduh dataset atas nama penulis.
6. Hasil mentah di `results/runs/` tidak diedit manual; laporan selalu dibangun ulang dengan `floodnet report`.
7. Training panjang dijalankan sebagai proses latar dan harus bisa dilanjutkan (resume): Linux/Mac
   `nohup ... > log 2>&1 &`; Windows `Start-Process` dengan log ke berkas (PRD §20, penyesuaian B).
8. Laporkan hasil apa adanya, termasuk yang tidak signifikan atau gagal.

## Konvensi

- Identifier bahasa Inggris; komentar, docstring, pesan CLI, dan grafik laporan bahasa Indonesia; gambar paper bahasa Inggris.
- Type hints pada fungsi publik; `dataclass` untuk struktur hasil.
- Setiap fase ditutup dengan `pytest` lulus + perintah verifikasi fase + commit bernomor fase (`F3: ...`).
- Referensi paper diverifikasi lewat Crossref (DOI, volume, halaman); klaim dicocokkan dengan isi paper.
