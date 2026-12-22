# PFDS — Personal Financial Decision Support System

Aplikasi **Sistem Cerdas** berbasis **Knowledge-Based Reasoning** dengan metode inferensi **Forward Chaining**.
Sistem membantu masyarakat umum (pendapatan tetap maupun tidak tetap) memantau anggaran, mendeteksi risiko
keuangan, dan membandingkan skenario alokasi dana ke target keuangan. Setiap rekomendasi bisa dijelaskan:
sistem menampilkan **fakta pemicu** dan **ID aturan** yang menghasilkannya.

## Struktur file

```
personal-financial-dss/
├── app.py                  # Antarmuka Streamlit + pengujian skenario TC01–TC10
├── knowledge_base.py       # Katalog fakta (IF/DF/INF) + aturan IF–THEN R01–R19 (KB-01..KB-04)
├── inference_engine.py     # Working Memory + loop Forward Chaining + pengelompokan hasil
├── financial_calculator.py # Fakta turunan, periode bulanan/mingguan, target, simulasi, mode otomatis, JSON
├── requirements.txt
└── README.md
```

Folder `data/pfds_data.json` dibuat otomatis saat pertama kali dijalankan (berisi data contoh).

## Menjalankan

```bash
pip install -r requirements.txt
streamlit run app.py          # buka UI
python app.py --selftest      # jalankan TC01–TC10 di terminal (tanpa UI)
```

Tombol **Muat data contoh** di sidebar mengisi skenario demo yang mengaktifkan hampir semua aturan
(defisit, overspending, kebutuhan minimum di bawah alokasi, target terlambat, dan aturan gabungan R18).

## Pseudocode → kode

| Langkah pseudocode | Lokasi |
|---|---|
| 1–2. Ambil input, hitung fakta turunan | `financial_calculator.build_facts()` |
| 3. Working Memory | `inference_engine.WorkingMemory` |
| 4. Daftar aturan yang sudah dijalankan | `fired` di `InferenceEngine.run()` |
| 5. Ulangi: cocokkan aturan, aktifkan, simpan ID pemicu | loop `while` di `InferenceEngine.run()` |
| 6. Berhenti jika tidak ada fakta baru | `if not new_fact: break` |
| 7. Kelompokkan hasil | `InferenceEngine._group()` → Financial Condition, Financial Alert, Budget Recommendation, Explanation |
| Fungsi utama | `inference_engine.forward_chaining(user_data, knowledge_base)` |

Ketentuan teknis yang diterapkan: fakta tidak terduplikasi (kunci = nama fakta + subjek, ID aturan tambahan
tetap dicatat), aturan diulang selama ada fakta baru, setiap fakta punya periode/satuan/sumber, dan konflik
aturan tidak saling membatalkan (kebijakan keselamatan: kebutuhan minimum tidak boleh otomatis dikurangi).

## Kelompok aturan

| Kelompok | Aturan |
|---|---|
| KB-01 Financial Condition | R01 defisit, R02 surplus, R03 buffer, R04 pendapatan konservatif, R05 pendapatan tidak tetap |
| KB-02 Spending Behavior | R06 overspending, R07 mendekati batas, R08 fleksibel berlebih, R09 proyeksi, R10 esensial berlebih |
| KB-03 Personal Context | R11 tanggungan, R12 uji konservatif, R13 di bawah kebutuhan minimum, R14 prioritas tinggi |
| KB-04 Financial Goals | R15 kekurangan dana, R16 target terlambat, R17 fleksibel & target, R18 aturan lintas kelompok, **R19** |

## Keputusan desain & asumsi (di luar teks spesifikasi)

- **R19 (tambahan):** INF10 *Budget Adjustment Candidate* ada di tabel fakta tetapi belum punya aturan, jadi ditambah R19.
- **Fakta tambahan:** IF15 buffer minimum, IF16 ambang peringatan (default 90%, bisa diubah), IF17 kontribusi target saat ini, DF14 total anggaran, DF15 sisa bulan. Dibutuhkan agar R03, R07, R16 bisa berjalan.
- **Penyimpanan:** JSON (`data/pfds_data.json`), bukan SQL. Struktur kunci mengikuti entitas spesifikasi:
  `profile` (users + financial_profiles), `income_records`, `categories` (categories + category_budgets),
  `transactions`, `goals`, `budget_scenarios` (+ alokasi), `inference_logs`, `budget_change_logs`;
  `knowledge_rules` = `RULES` di `knowledge_base.py`.
- **Pemantauan mingguan:** 4 rentang aktual (tgl 1–7, 8–14, 15–21, 22–akhir bulan). Pembagian awal proporsional
  jumlah hari; total mingguan tidak boleh melebihi anggaran bulanan. Sisa bulanan selalu dihitung langsung dari
  transaksi, sehingga tidak ada hitung ganda.
- **Pendapatan konservatif:** estimasi yang diisi pengguna bila ada, kalau tidak pendapatan terendah pada riwayat.
- **Total pemasukan** periode memakai transaksi pemasukan; bila belum ada, dipakai rata-rata riwayat (ditandai "estimasi").
- **Kategori `tabungan`/`target`** tidak dihitung sebagai pengeluaran untuk analisis defisit dan overspending.
- **Saldo tersedia** = saldo awal + semua pemasukan − semua pengeluaran sampai akhir periode.
- **Proyeksi pengeluaran:** aktual + sisa hari × laju harian (campuran laju berjalan dan histori). Kategori `kewajiban`
  tidak diekstrapolasi, dan laju baru dipakai setelah 5 hari agar belanja besar di awal bulan tidak menimbulkan false positive.
- **Mode otomatis:** hanya memindahkan alokasi ke depan, tidak menyentuh transaksi. Sumber hanya kategori fleksibel,
  tidak turun di bawah batas minimum/kebutuhan minimum, tujuan tidak melewati batas maksimum, dan setiap perubahan
  dalam batas perubahan serta tercatat di `budget_change_logs`. Bila tidak ada alternatif yang memenuhi batasan,
  sistem berhenti dan meminta keputusan pengguna. Kekurangan kebutuhan minimum didahulukan sebelum target lain.
- **Dana Budget Simulation** = pendapatan (konservatif/rata-rata) − kebutuhan minimum & kewajiban − batas minimum
  kategori fleksibel − cicilan pemulihan buffer (kekurangan buffer dibagi 3 bulan). Total kontribusi skenario tidak
  boleh melebihi dana ini.

## Pengujian

`python app.py --selftest` (atau halaman **Pengujian Sistem**) menjalankan TC01–TC10. Tiap kasus diuji dengan
skenario positif dan negatif, sehingga **false negative** (gagal mendeteksi) dan **false positive**
(peringatan yang tidak perlu) tercatat.

## Tips presentasi

1. Buka **Muat data contoh**, lalu tunjukkan *Dashboard → Hasil Inferensi*.
2. Buka tab **Penjelasan & Working Memory**: tunjukkan rantai inferensi, yaitu fakta hasil satu aturan menjadi syarat
   aturan lain (R12 dari R05, R08/R10 dari R06, R18 dari R06 + R14 + R16, R19 dari R18). Siklus terakhir selalu
   memastikan tidak ada fakta baru, itulah kondisi berhenti Forward Chaining.
3. Tunjukkan **Mode Persetujuan Anggaran** (usulan realokasi dalam batas pengguna) dan **Budget Simulation**.
4. Tutup dengan halaman **Pengujian Sistem**.
