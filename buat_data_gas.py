# -*- coding: utf-8 -*-
"""buat_data_gas.py - membuat data SIMULASI untuk ujian soft sensor gas CO di ruang mesin kapal.

PEMAKAIAN : python buat_data_gas.py KODE
KODE      : kode kelompok = DUA DIGIT TERAKHIR NRP KETUA kelompok (0 sampai 99).
            Contoh: NRP berakhiran 108 -> python buat_data_gas.py 8
                    NRP berakhiran 145 -> python buat_data_gas.py 45
            Angka 45 pada contoh HANYA contoh. Anda WAJIB mengganti dengan KODE kelompok Anda, karena KODE
            menentukan data yang Anda terima (tiap kelompok mendapat data berbeda). Kode lebih dari 99
            otomatis diambil dua digit terakhirnya. Catat KODE di laporan; jangan diubah setelah mulai bekerja.
KELUARAN  : data_gas.csv (6 hari, 1 sampel per 10 menit)
KOLOM     : jam, rasio_sensor, T_ruang (C), RH (%), kipas (%), CO_ref (ppm)
rasio_sensor = Rs/R0 dari sensor gas murah tipe semikonduktor (nilainya turun bila CO naik, dan ikut dipengaruhi
suhu dan kelembapan); CO_ref = pembacaan penganalisis gas standar (mahal, lambat)."""

import sys
import numpy as np


def parameter_sensor(kode):
    """Sifat sensor tiap kelompok sedikit berbeda (toleransi pabrik): gain, pangkat, pengaruh suhu dan kelembapan."""
    r = np.random.default_rng(1000 + kode)
    return dict(
        A=r.uniform(1.8, 2.2), pangkat=r.uniform(0.50, 0.60), kT=r.uniform(0.016, 0.024), kH=r.uniform(0.006, 0.010)
    )


def rasio_ideal(co, T, RH, p):
    """Model sensor semikonduktor: hukum pangkat terhadap CO, dengan pengaruh silang suhu dan kelembapan."""
    return p["A"] * (co + 1.0) ** (-p["pangkat"]) * np.exp(-p["kT"] * (T - 30.0)) * np.exp(-p["kH"] * (RH - 65.0))


def buat(kode, hari=6, seed_ekstra=0, naik_T=0.0, drift=1.0, laju=0.035):
    """kode = 0..99 (dua digit terakhir NRP ketua). Jadwal kejadian CO sama untuk semua kelompok (agar soal setara),
    sedangkan sifat sensor, kipas, besar tiap kejadian, dan noise berbeda per kelompok."""
    kode = int(kode) % 100
    rj = np.random.default_rng(45 + 7919 * (seed_ekstra > 0) + seed_ekstra)  # jadwal kejadian (waktu): tetap
    rk = np.random.default_rng(kode + seed_ekstra)  # variasi per kelompok
    p = parameter_sensor(kode)
    per = 144
    N = hari * per
    jam = np.tile(np.arange(per) / 6.0, hari)
    kipas = np.repeat(rk.uniform(40, 85, N // 36 + 1), 36)[:N]
    muncul = (rj.random(N) < laju) & (jam >= 7) & (jam <= 17)
    amp = rj.uniform(12, 45, N) * rk.uniform(0.9, 1.1, N)
    co = np.zeros(N)
    c = 2.0
    for k in range(N):
        r = 0.03 + 0.0017 * kipas[k]
        c = 2.0 + (c - 2.0) * np.exp(-r)
        if muncul[k]:
            c += amp[k]
        co[k] = c
    T = 33 + naik_T + 3 * np.sin(np.pi * (jam - 8) / 12) + rk.normal(0, 0.4, N)
    RH = np.clip(68 - 8 * np.sin(np.pi * (jam - 8) / 12) + rk.normal(0, 2.0, N), 40, 95)
    rasio = rasio_ideal(co, T, RH, p) * drift * (1 + rk.normal(0, 0.03, N))  # noise sensor 3%
    return np.column_stack(
        [jam, rasio, T + rk.normal(0, 0.3, N), RH + rk.normal(0, 2.0, N), kipas, co + rk.normal(0, 0.5, N)]
    )  # noise alat referensi 0,5 ppm


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Isi KODE kelompok (dua digit terakhir NRP ketua), contoh: python buat_data_gas.py 8")
    kode = int(sys.argv[1]) % 100  # KODE kelompok Anda, bukan angka contoh 45
    X = buat(kode)
    np.savetxt(
        "data_gas.csv", X, delimiter=",", fmt="%.4f", comments="", header="jam,rasio_sensor,T_ruang,RH,kipas,CO_ref"
    )
    print(
        f"data_gas.csv dibuat: {len(X)} baris (kode kelompok {kode}); CO {X[:,5].min():.1f} sampai {X[:,5].max():.1f} ppm"
    )
