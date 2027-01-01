# -*- coding: utf-8 -*-
"""template_softsensor_gas.py - kerangka ujian soft sensor gas CO di ruang mesin kapal.
Lengkapi HANYA bagian bertanda ### ISI ###. Fungsi rmse, cek_spesifikasi, dan cocokkan_manual sudah disediakan."""
import pickle
import warnings

import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
AMBANG_REF = 25.0              # ambang bahaya pada CO referensi, ppm (contoh latihan; praktik nyata mengikuti regulasi K3)
IDX_FNFP = range(0)            # diisi otomatis di bawah: 5 sampel uji sekitar kejadian CO pertama pada data uji


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def cek_spesifikasi(rl, ru, fn, fp):
    """Mencetak lolos/tidak untuk 4 spesifikasi pada data uji."""
    s = [("S1  RMSE uji <= 1,5 ppm", ru <= 1.5), ("S2  RMSE uji - RMSE latih <= 0,8 ppm", ru - rl <= 0.8),
         ("S3  Bahaya tidak terdeteksi (FN) <= 1", fn <= 1), ("S4  Alarm palsu (FP) <= 8", fp <= 8)]
    for nama, ok in s:
        print(f"  {nama:42s} {'LOLOS' if ok else 'TIDAK'}")


def cocokkan_manual(model, sc, X, y, n, ambang_ss):
    """Mencetak data untuk tiga pertanyaan tertulis (hitung dengan tangan, lalu cocokkan)."""
    Xte, yte = X[n:], y[n:]
    pred = model.predict(sc.transform(Xte))
    print("\n--- Pertanyaan tertulis Langkah 1: normalisasi ---")
    print(f"rasio_sensor latih: mean = {X[:n, 0].mean():.4f}, simpangan baku = {X[:n, 0].std():.4f}")
    print(f"rasio_sensor sampel uji ke-0 = {Xte[0, 0]:.4f} -> z = {sc.transform(Xte[:1])[0, 0]:.3f}")
    print("\n--- Pertanyaan tertulis Langkah 2: error, MSE, RMSE (3 sampel uji pertama) ---")
    for i in range(3):
        print(f"sampel {i}: referensi = {yte[i]:.3f}  prediksi = {pred[i]:.3f}  error = {pred[i] - yte[i]:+.3f}")
    print(f"RMSE 3 sampel = {rmse(yte[:3], pred[:3]):.3f}")
    print(f"\n--- Pertanyaan tertulis Langkah 3: FN dan FP (sampel uji {IDX_FNFP.start} sampai {IDX_FNFP.stop - 1}) ---")
    for i in IDX_FNFP:
        a, b = yte[i] >= AMBANG_REF, pred[i] >= ambang_ss
        print(f"sampel {i}: referensi = {yte[i]:.3f} ({'bahaya' if a else 'aman'})  prediksi = {pred[i]:.3f} "
              f"({'waspada' if b else 'aman'})  -> {'benar' if a == b else ('FN' if a else 'FP')}")


# ---------- Langkah 1. Data: muat, bagi berurutan waktu, normalisasi ----------
data = np.loadtxt("data_gas.csv", delimiter=",", skiprows=1)
X = data[:, 1:5]               # rasio_sensor, T_ruang, RH, kipas
y = data[:, 5]                 # CO_ref (penganalisis standar)
n = int(0.7 * len(y))          # 70% awal latih, 30% akhir uji (berurutan waktu)
sc = StandardScaler().fit(X[:n])           # statistik dari data latih saja
Xtr, Xte = sc.transform(X[:n]), sc.transform(X[n:])
ytr, yte = y[:n], y[n:]
_i0 = int(np.argmax(yte >= AMBANG_REF))                  # kejadian bahaya pertama pada data uji
IDX_FNFP = range(_i0 + 1, _i0 + 6)                     # 5 sampel uji untuk pertanyaan tertulis 3

# ---------- Langkah 2. Model: pembanding linier dan JST ----------
model = {"Regresi linier": LinearRegression().fit(Xtr, ytr)}
ARSITEKTUR = [(1,), (3,), (50, 50)]       # minimal tiga pilihan arsitektur JST
for hid in ARSITEKTUR:
    model[f"JST {hid}"] = MLPRegressor(__
        hidden_layer_sizes=hid, 
        activation="tanh", 
        solver="lbfgs", 
        max_iter=5000, 
        random_state=1
    ).fit(Xtr, ytr)

print(f"{'model':16s} {'RMSE latih':>11s} {'RMSE uji':>9s}")
for nama, m in model.items():
    print(f"{nama:16s} {rmse(ytr, m.predict(Xtr)):11.3f} {rmse(yte, m.predict(Xte)):9.3f}")

PILIHAN = "JST (3,)"          # Nanti bisa disesuaikan jika hasil tabel Anda berbeda

# ---------- Langkah 3. Uji kelayakan: ambang peringatan soft sensor ----------
AMBANG_SS = 22.0        # rentang wajib 18 sampai 25 ppm; 22.0 adalah margin awal yang bagus
pred = model[PILIHAN].predict(Xte)
fn = int(np.sum((yte >= AMBANG_REF) & (pred < AMBANG_SS)))   # bahaya tidak terdeteksi
fp = int(np.sum((yte < AMBANG_REF) & (pred >= AMBANG_SS)))   # alarm palsu

rl, ru = rmse(ytr, model[PILIHAN].predict(Xtr)), rmse(yte, pred)
print(f"\nModel terpilih: {PILIHAN}  AMBANG_SS = {AMBANG_SS}  FN = {fn}  FP = {fp}  (dari {len(yte)} sampel uji)")
cek_spesifikasi(rl, ru, fn, fp)
cocokkan_manual(model[PILIHAN], sc, X, y, n, AMBANG_SS)

# ---------- Simpan model untuk demo (jangan diubah) ----------
with open("model_terpilih.pkl", "wb") as f:
    pickle.dump({"nama": PILIHAN, "scaler": sc, "model": model[PILIHAN], "ambang_ss": AMBANG_SS}, f)

fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
ax[0].plot(yte, label="CO referensi"); ax[0].plot(pred, "--", label="CO soft sensor")
ax[0].axhline(AMBANG_SS, color="r", lw=0.8); ax[0].set_xlabel("sampel uji (10 menit)"); ax[0].set_ylabel("CO (ppm)")
ax[0].legend(fontsize=8); ax[0].set_title(PILIHAN)
ax[1].scatter(yte, pred, s=8); lo, hi = yte.min(), yte.max()
ax[1].plot([lo, hi], [lo, hi], "r--"); ax[1].set_xlabel("CO referensi (ppm)"); ax[1].set_ylabel("CO prediksi (ppm)")
plt.tight_layout(); plt.savefig("hasil_softsensor_gas.png", dpi=120); plt.show()
