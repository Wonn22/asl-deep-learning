# Pengenalan Isyarat ASL (Custom CNN vs ResNet18 vs MobileNetV3-Small)

Tujuan proyek ada di [PROJECT_BRIEF.md](PROJECT_BRIEF.md). **Mulai membaca dari
[docs/01_status/PROJECT_STATUS.md](docs/01_status/PROJECT_STATUS.md).**

## Peta folder

| Folder | Isi | Tahap |
|---|---|---|
| `archive/` | Dataset mentah Kaggle (jangan diubah) | - |
| `data/splits/` | Pembagian train/val/test (v1, kandidat v2, **v2 aktif**) | Data |
| `src/data/` | Kode inspeksi, review, dan pembuatan split | Data |
| `src/models/` | Definisi 3 model | Model |
| `src/training/` | Kode training dan checkpoint | Model |
| `src/evaluate.py` | Evaluasi test untuk checkpoint beku | Evaluasi |
| `src/benchmark.py` | Benchmark latensi/ukuran model | Benchmark |
| `tests/` | Tes unit | - |
| `docs/01_status/` | Status, handoff, log aktivitas | Baca dulu |
| `docs/02_data/` | Pipeline data dan rencana perbaikan data | Data |
| `docs/03_model/` | Desain model, rencana dan hasil training v2 | Model |
| `results/` | Semua keluaran eksperimen (lihat [results/README.md](results/README.md)) | Semua |

## Alur tahapan

1. Inspeksi dan review data -> 2. Split dan perbaikan kebocoran -> 3. Training 3 model (v2)
-> 4. Evaluasi test -> 5. Benchmark -> **6. Aplikasi webcam (belum dibuat)**

Catatan: nama folder di `results/` dan `data/splits/` sengaja tidak diubah karena
dirujuk langsung oleh kode (`evaluate.py`, `benchmark.py`, runner training) dan oleh
manifest/hash checkpoint beku.

## Aplikasi webcam

Buat environment aplikasi terpisah dan pasang dependensinya:

```powershell
py -3.12 -m venv .venv-app
.\.venv-app\Scripts\python.exe -m pip install -r requirements-app.txt
```

Jalankan klasifikasi webcam berikut (pertama kali, model hand landmarker resmi MediaPipe diunduh ke models/mediapipe/):


```powershell
.\.venv-app\Scripts\python.exe -m src.app.webcam --model mobilenet_v3_small
```

Gunakan `--device cpu` untuk inferensi CPU, `--camera 1` untuk kamera lain, atau `--source path\to\video.mp4` untuk masukan offline. Opsi `--no-display --max-frames 60` mencetak ringkasan dalam JSON. Pad bawaan 0.25. Flip input bawaan `auto` membalik crop saat handedness MediaPipe pada frame kamera asli (sebelum preview dicerminkan) terbaca `Left`; gunakan `--flip-input on|off` untuk memilih manual. `--mirror` hanya membalik preview. Jendela **Model input** aktif secara bawaan; matikan dengan `--no-debug`.

Mode kuis memilih huruf acak tanpa pengulangan secara bawaan:

```powershell
.\.venv-app\Scripts\python.exe -m src.app.webcam --model mobilenet_v3_small --mode quiz --quiz-count 10 --quiz-seed 42
```

Tahan pose yang benar hingga lingkaran penuh. `--quiz-time 8`, `--quiz-hold 0.8`, `--quiz-threshold 0.60`, `--quiz-difficulty lenient`, `--quiz-letters A,M,N`, dan `--quiz-count 10` mengatur sesi. Kuis mendukung `--no-display --max-frames` untuk smoke run; setiap hasil soal dicatat langsung ke `captures/quiz/` sebagai JSONL, termasuk nomor ronde dan soal.

Saat preview berjalan, `f` menggilir auto → on → off, `[` / `]` mengubah pad 0.05, `d` mengubah jendela debug, `s` menyimpan snapshot (free) atau melewati soal (quiz), dan `q` / Esc keluar. Dalam kuis, `space` / `n` lanjut setelah hasil; `r` memulai ronde baru.

## Model landmark (v3, disarankan untuk webcam)

Classifier kecil di atas 21 titik landmark tangan MediaPipe. Tidak bergantung pada warna, latar, atau ukuran crop.

```powershell
.\.venv-app\Scripts\python.exe -m src.app.webcam --model landmark_mlp
```

Bila dua huruf punya probabilitas berdekatan (selisih < 0.20), label menampilkan keduanya, misalnya `Q / H`. Checkpoint dibaca dari `models/landmark_mlp.pt` (diabaikan git, `*.pt`); buat ulang dengan:

```powershell
.\.venv-app\Scripts\python.exe src\v3\build_cache.py
.\.venv-app\Scripts\python.exe src\v3\build_external_cache.py
.\.venv-app\Scripts\python.exe src\v3\train_mlp.py --external-train P1 P2 P3 P4 P5 P6 P7 P8 P9 --external-val P10 --out-dir results\v3\landmark_mlp_final
copy results\v3\landmark_mlp_final\landmark_mlp.pt models\landmark_mlp.pt
.\.venv-app\Scripts\python.exe src\v3\cv_signers.py   # uji antar-signer: 5 putaran, 2 signer ditahan per putaran
```

## Aplikasi web (berjalan di browser)

Folder `web/` berisi aplikasi statis: kamera, MediaPipe JS, dan model landmark MLP semuanya berjalan di browser, tanpa server Python dan tanpa mengirim video ke mana pun. Ada mode Bebas, Kuis, dan Panduan huruf (foto contoh A-Y tanpa J dan Z).

```powershell
.\.venv-app\Scripts\python.exe -m http.server 8000 --directory web
```

Buka http://localhost:8000. Kamera hanya bisa dipakai lewat `localhost` atau `https`, jadi halaman tidak bisa dibuka langsung dari file. Untuk dipublikasikan, unggah isi `web/` ke hosting statis apa pun (misalnya GitHub Pages).

Model web diekspor dari `models/landmark_mlp.pt`, dengan BatchNorm digabung ke lapisan linear. Ulangi ekspor setiap kali model dilatih ulang:

```powershell
.\.venv-app\Scripts\python.exe -m src.app.export_web_assets   # model, data uji paritas, foto contoh huruf
node --test web/tests/parity.test.mjs web/tests/quiz.test.mjs   # fitur dan probabilitas JS harus sama dengan Python
```

`web/tests/selftest.html` (dibuka lewat server di atas) menjalankan MediaPipe JS dan model pada 24 foto contoh di browser. Folder `web/vendor/mediapipe` adalah salinan `@mediapipe/tasks-vision` 1.4.0 (Apache-2.0) agar aplikasi jalan tanpa internet.

## Sumber data dan model terlatih

| Sumber | Peran | Tautan |
|---|---|---|
| ASL Alphabet (grassknoted) | Training utama | https://www.kaggle.com/datasets/grassknoted/asl-alphabet |
| ASL-HG, 10 signer, CC BY 4.0 (Mendeley Data) | Training signer P1-P9, validasi P10 untuk model landmark; akurasi antar-signer diukur dengan `src\v3\cv_signers.py` | https://data.mendeley.com/datasets/j4y5w2c8w9 |
| MediaPipe Hand Landmarker (Google) | Deteksi tangan dan landmark, tidak dilatih ulang | https://developers.google.com/mediapipe/solutions/vision/hand_landmarker/python |
| Bobot ImageNet torchvision (ResNet18, MobileNetV3-Small) | Inisialisasi model CNN v2 | https://pytorch.org/vision/stable/models.html |

Untuk laporan, salin judul lengkap, penulis, dan DOI ASL-HG dari halaman Mendeley di atas (belum diverifikasi di sini).
