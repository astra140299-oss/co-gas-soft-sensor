
import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

# Membaca dataset kelompok
data = np.loadtxt("data_gas.csv", delimiter=",", skiprows=1)

X = data[:, 1:5]
y = data[:, 5]

# Membagi data 70% latih dan 30% uji
n = int(0.7 * len(y))
Xtr, Xte = X[:n], X[n:]
ytr, yte = y[:n], y[n:]

# Fungsi menghitung RMSE
def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))

# Fungsi membuat JST dengan arsitektur terpilih
def buat_model():
    return MLPRegressor(
        hidden_layer_sizes=(3,),
        activation="tanh",
        solver="lbfgs",
        max_iter=5000,
        random_state=1
    )

# ==========================================
# C1. UJI PENGARUH MASING-MASING MASUKAN
# ==========================================

print("\n=== C1. UJI PERAN MASUKAN ===")

KASUS = [
    ("Semua masukan",    [0, 1, 2, 3]),
    ("Tanpa rasio_sensor", [1, 2, 3]),
    ("Tanpa T_ruang",      [0, 2, 3]),
    ("Tanpa RH",           [0, 1, 3]),
    ("Tanpa kipas",        [0, 1, 2])
]

print(f"{'Kasus':25s} {'RMSE uji':>10s}")

for nama, kol in KASUS:

    # Normalisasi masukan terpilih
    sc = StandardScaler().fit(Xtr[:, kol])

    Xtr_baru = sc.transform(Xtr[:, kol])
    Xte_baru = sc.transform(Xte[:, kol])

    # Melatih ulang JST
    model = buat_model()
    model.fit(Xtr_baru, ytr)

    # Prediksi dan hitung RMSE
    pred = model.predict(Xte_baru)
    hasil = rmse(yte, pred)

    print(f"{nama:25s} {hasil:10.3f} ppm")


# ==========================================
# C2. UJI EKSTRAPOLASI
# ==========================================

print("\n=== C2. UJI EKSTRAPOLASI ===")

# Pilih data latih dengan CO <= 20 ppm
mask_latih = ytr <= 20

Xtr_ext = Xtr[mask_latih]
ytr_ext = ytr[mask_latih]

# Normalisasi berdasarkan data latih terbatas
sc_ext = StandardScaler().fit(Xtr_ext)

# Melatih JST dengan data terbatas
model_ext = buat_model()
model_ext.fit(
    sc_ext.transform(Xtr_ext),
    ytr_ext
)

# Prediksi seluruh data uji
pred_ext = model_ext.predict(
    sc_ext.transform(Xte)
)

# Pisahkan dua kelompok data uji
mask_rendah = yte <= 20
mask_tinggi = yte > 25

# Menghitung RMSE masing-masing kelompok
print("Jumlah data latih terbatas:", len(ytr_ext))

if np.any(mask_rendah):
    hasil_rendah = rmse(
        yte[mask_rendah],
        pred_ext[mask_rendah]
    )
    print(f"CO <= 20 ppm : {hasil_rendah:.3f} ppm")
else:
    print("Tidak ada sampel uji CO <= 20 ppm")

if np.any(mask_tinggi):
    hasil_tinggi = rmse(
        yte[mask_tinggi],
        pred_ext[mask_tinggi]
    )
    print(f"CO > 25 ppm  : {hasil_tinggi:.3f} ppm")
else:
    print("Tidak ada sampel uji CO > 25 ppm")
