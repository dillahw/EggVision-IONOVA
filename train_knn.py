from common import *
import joblib
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier

def main():
    root = BASE/'Data_Training'
    rows=[]
    for label in LABELS:
        folder=root/label
        if not folder.is_dir(): raise SystemExit(f'Folder belum ada: {folder}')
        for path in images(folder):
            row=extract(path,BASE/'ROI_Training'/label)
            if row is not None: rows.append(dict(row,Label=label))
    df=pd.DataFrame(rows)
    if df.empty: raise SystemExit('Tidak ada data.')
    save(df,'dataset_rgb')
    counts=df.Label.value_counts().reindex(LABELS,fill_value=0)
    print(counts)
    if counts.min()<3: raise SystemExit('Minimal teknis: 3 citra per kelas. Gunakan telur berbeda; jumlah ini bukan kecukupan ilmiah.')
    stats=df.groupby('Label')[FEATURES].agg(['min','max','mean','std'])
    stats.columns=['_'.join(c) for c in stats.columns]
    save(stats.reset_index(),'rentang_rgb')
    model=Pipeline([('scaler',StandardScaler()),('knn',KNeighborsClassifier(n_neighbors=3,metric='euclidean'))])
    model.fit(df[FEATURES],df.Label)
    joblib.dump(model,BASE/'model_knn.pkl')
    print('Model disimpan. Evaluasi independen: jalankan test_knn.py.')

if __name__=='__main__': main()
