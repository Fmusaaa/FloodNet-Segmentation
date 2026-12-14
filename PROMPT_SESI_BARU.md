# Prompt untuk sesi Claude Code baru

1. Buka Claude Code dengan folder kerja `~/FloodNet-Segmentation`.
2. Salin seluruh isi blok di bawah ke sesi baru.
3. Unduh dataset FloodNet dari link Dropbox di https://github.com/BinaLab/FloodNet-Supervised_v1.0 dan ekstrak ke
   `~/FloodNet-Segmentation/data/raw/` (boleh sambil Claude mengerjakan Fase 1).

---

```text
Baca CLAUDE.md dan docs/PRD.md di folder ini secara lengkap. Ini proyek baru yang dibangun dari nol:
segmentasi semantik multikelas (10 kelas) dataset FloodNet, membandingkan U-Net + ResNet-34 dan
DeepLabV3+ + ResNet-50 (ImageNet), dengan DeepLabV3+ + ResNet-34 sebagai kontrol encoder.

Saya ingin BELAJAR, bukan cuma menerima hasil:
- Sebelum menulis kode, jelaskan dengan bahasa Indonesia sederhana + analogi: segmentasi biner vs multikelas,
  softmax/argmax, U-Net, DeepLabV3+ (atrous + ASPP), ResNet-34 vs ResNet-50, transfer learning,
  Cross Entropy + Dice, mIoU/IoU per kelas/Dice/pixel accuracy, confusion matrix, ketidakseimbangan kelas.
- Tunjukkan ringkasan rencana kerja per fase (PRD §16) dan keputusan §17, lalu TUNGGU persetujuan saya.
- Sebelum tiap fase, jelaskan singkat apa yang akan dilakukan dan kenapa.
- Setelah selesai, jelaskan fungsi utama baris demi baris dan cara membaca tiap tabel/grafik
  di docs/PENJELASAN.md.

Aturan penting:
- Ikuti PRD. Semua angka dari configs/. Data test hanya dipakai sekali di akhir.
- ID kelas di mask harus diverifikasi dari data (README hanya daftar bernomor 1–10).
- Saya yang mengunduh dataset dari Dropbox ke data/raw/. Kalau belum ada, kerjakan Fase 1 dulu
  lalu tunggu saya.
- Training dijalankan di GPU NVIDIA saya. Siapkan perintah/notebook yang tahan sesi ditutup (nohup + resume).
- Mac saya (Apple M4) dipakai untuk pengembangan dan smoke test saja.
- Commit di akhir setiap fase dengan pesan yang menyebut nomor fase. Buat repo GitHub baru (private).

Mulai dari Fase 0: ringkas PRD dalam 10 poin, jelaskan konsep di atas, tampilkan keputusan §17,
lalu tunggu persetujuan saya.
```
