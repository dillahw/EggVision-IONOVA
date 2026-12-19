
from pathlib import Path
import pandas as pd
from common import extract, EXT

BASE = Path(__file__).resolve().parent
INPUT = BASE / "Data_Sampel"
OUTPUT = BASE / "ROI_Sampel"

INPUT.mkdir(exist_ok=True)
OUTPUT.mkdir(exist_ok=True)

data = []

files = sorted(
    p for p in INPUT.rglob("*")
    if p.is_file() and p.suffix.lower() in EXT
)

for i, path in enumerate(files, 1):
    print(f"[{i}/{len(files)}] {path.name}")

    folder_output = OUTPUT / path.parent.relative_to(INPUT)

    hasil = extract(path, folder_output)

    if hasil is not None:
        hasil["Kelompok"] = str(path.parent.relative_to(INPUT))
        hasil["Label"] = ""
        data.append(hasil)

if data:
    df = pd.DataFrame(data)
    df.to_excel(BASE / "hasil_rgb_sampel.xlsx", index=False)
    df.to_csv(BASE / "hasil_rgb_sampel.csv", index=False)

    print("\nEkstraksi selesai!")
    print(f"Berhasil: {len(data)} dari {len(files)} foto")
    print("Hasil: hasil_rgb_sampel.xlsx")
else:
    print("Tidak ada sampel yang berhasil diproses.")
