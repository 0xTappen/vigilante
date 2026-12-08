# VIGILANTE // Real-Time Drowsiness Detector

Sistem deteksi kantuk lokal dengan **Astro** sebagai frontend dan **FastAPI + OpenCV + MediaPipe Face Mesh** sebagai backend computer vision. Webcam hanya dibuka oleh Python setelah tombol Start ditekan. Video beranotasi dikirim melalui MJPEG lokal, dan angka telemetri melalui Server-Sent Events (SSE). Sistem melacak hingga **4 orang** dalam satu frame.

## Persyaratan

- Windows 10/11, webcam, Chrome atau Edge.
- Python **3.10–3.12** tersedia sebagai `py` atau `python`.
- Node.js **20.19+ / 22.12+** dan npm.

Gunakan dua jendela PowerShell.

### Jendela 1: backend

```powershell
cd 'E:\Kampus\Semester 5\Komputer Vision\ProjekAkhir\backend'
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
uvicorn main:app --host 127.0.0.1 --port 8000
```

Jika `.venv` sudah dibuat di komputer ini, jalankan backend langsung tanpa aktivasi:

```powershell
cd 'E:\Kampus\Semester 5\Komputer Vision\ProjekAkhir\backend'
.\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Jika tidak ada Python 3.12, ganti `py -3.12` dengan `py -3.11` atau `python`. Jika aktivasi PowerShell diblokir, jalankan `Set-ExecutionPolicy -Scope Process Bypass` di jendela itu saja lalu aktivasi ulang.

### Jendela 2: frontend

```powershell
cd 'E:\Kampus\Semester 5\Komputer Vision\ProjekAkhir\frontend'
npm install
npm run dev
```

Buka `http://localhost:4321`. API tersedia di `http://127.0.0.1:8000/health` dan dokumentasinya di `http://127.0.0.1:8000/docs`. Untuk memeriksa frontend: `npm run check` lalu `npm run build`.

## Alur aplikasi

1. **START MONITORING** memanggil `POST /control` dengan `start`; backend membuka kamera dan memproses frame di thread tunggal.
2. OpenCV membalik frame secara horizontal, MediaPipe mendeteksi hingga 4 wajah, dan NumPy menghitung EAR/MAR memakai koordinat piksel untuk setiap orang. Tracker mencocokkan posisi wajah antar-frame agar ID sementara `P01`, `P02`, dan seterusnya tetap terhubung ke timer masing-masing. Kontur dan label berwarna digambar pada setiap wajah di Python. JPEG dari frame tersebut tersedia melalui `GET /video_feed`.
3. `GET /telemetry` mengirim data setiap 50 ms, termasuk daftar `people`, `face_count`, dan `primary_person_id`. Frontend memperbarui kartu setiap orang, EAR/MAR orang yang sedang menjadi fokus, FPS, dan hitungan sesi tanpa memproses gambar. Jika beberapa orang terdeteksi mengantuk, banner menyebut semua ID yang sedang dalam status bahaya.
4. Kedua mata harus berada di bawah ambang EAR selama durasi pemicu untuk menandai **DROWSY**. Status `EYES // CLOSED` muncul segera saat kedua mata tertutup. MAR di atas ambang selama durasi yang sama atau tiga menguap selesai dalam 60 detik juga memberi peringatan.
5. MediaPipe Hands memeriksa ujung jari di sekitar mata setiap dua frame. Kontak saja ditandai `HAND // NEAR EYE`; status **RUBBING** dan alarm muncul setelah jari bergerak bolak-balik cukup lama. Kontak tangan juga menunda penghitung mata tertutup agar oklusi tidak dianggap kantuk. Hitungan `EYE RUBS` bertambah satu kali per gerakan kontak berkelanjutan.
6. **PAUSE / IDLE** menghentikan kamera dan MJPEG; statistik sesi tetap ada. **RESET** mengembalikan hitungan ke nol. Slider dan toggle landmark mengirim `POST /config` langsung.

Rumus EAR: `(|p2-p6| + |p3-p5|) / (2|p1-p4|)`, dirata-ratakan pada kedua mata. MAR: rata-rata tiga jarak vertikal bibir dibagi lebar mulut. Durasi menggunakan `time.monotonic()` agar tidak bergantung pada FPS atau perubahan jam sistem. ID orang hanya didasarkan pada posisi wajah dalam video; saat wajah hilang terlalu lama atau orang saling melintas, ID bisa berubah. Ini bukan pengenalan identitas biometrik.

## Kalibrasi dan batasan

Nilai awal yang lebih peka: EAR `0.26`, MAR `0.60`, durasi `1.5s`, ambang gerakan kucek mata `0.55` lebar mata. Baca nilai saat mata terbuka/tertutup dan mulut normal/menguap, lalu sesuaikan ambang di antara nilai tersebut. Slider **EYE RUB MOTION** lebih rendah berarti lebih peka terhadap gerakan; nilai lebih tinggi menuntut gerakan yang lebih jelas. Kacamata, pencahayaan, sudut wajah, tangan yang menutup landmark, dan kualitas webcam memengaruhi hasil. FPS bergantung pada perangkat; 24–30 FPS merupakan target, bukan jaminan. Aplikasi ini adalah prototipe tugas computer vision, bukan perangkat keselamatan bersertifikat.

## Rujukan implementasi

- [Topik GitHub drowsiness-detection](https://github.com/topics/drowsiness-detection): sumber penelusuran proyek sejenis.
- [Tandon-A/Drowsiness-Detection-Mediapipe](https://github.com/Tandon-A/Drowsiness-Detection-Mediapipe/blob/main/inference.py): acuan pemetaan landmark mata dan mulut serta perhitungan rasio berbasis jarak. Proyek ini memakai rumus EAR enam titik sesuai PRD dan membangun logika temporal sendiri, tanpa dependensi model klasifikasi dari repo tersebut.
- [hargunsiingh/driver-drowsiness-detection](https://github.com/hargunsiingh/driver-drowsiness-detection): contoh pemisahan detector Python dan antarmuka pemantauan serta pemakaian EAR/MAR.
- [MediaPipe Face Mesh](https://github.com/google-ai-edge/mediapipe): implementasi resmi pelacakan landmark wajah.
