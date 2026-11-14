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
