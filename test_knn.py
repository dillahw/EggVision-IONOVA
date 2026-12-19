from common import *
import joblib
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

def main():
    root=BASE/'Data_Test'
    if not root.is_dir(): raise SystemExit('Data_Test belum ada.')
    model=joblib.load(BASE/'model_knn.pkl')
    if set(model.classes_)!=set(LABELS): raise SystemExit('Lat' \
    '' \
    'ih ulang model dengan tiga kelas baru.')
    rows=[]
    sources=[(root/label,label) for label in LABELS if (root/label).is_dir()]+[(root,None)]
    for folder,label in sources:
        for path in images(folder):
            row=extract(path,BASE/'ROI_Test'/(label or 'Tanpa_Label'))
            if row is None: continue
            pred=model.predict(pd.DataFrame([row])[FEATURES])[0]
            saran={"Normal":"Warna sesuai kelas acuan; periksa kadar garam secara terpisah.","Kurang_Sesuai":"Tinjau parameter proses dan konfirmasi warna secara visual.","Tidak_Normal":"Periksa ulang warna dan mutu dengan metode independen."}[pred]
            rows.append(dict(row,Label_Aktual=label,Prediksi=pred,Saran=saran,Benar=(label==pred if label else None)))
            print(path.name,pred)
    if not rows: raise SystemExit('Tidak ada hasil uji.')
    df=pd.DataFrame(rows)
    save(df,'hasil_uji')
    # Jangan menyertakan sampel tanpa label dalam evaluasi.
    known=df.dropna(subset=['Label_Aktual'])
    if known.empty:
        print('Tidak ada label aktual; akurasi tidak dapat dihitung.')
        return
    a,p=known.Label_Aktual,known.Prediksi
    cm=confusion_matrix(a,p,labels=LABELS)
    report=pd.DataFrame(classification_report(a,p,labels=LABELS,output_dict=True,zero_division=0)).T
    matrix=pd.DataFrame(cm,index=LABELS,columns=LABELS)
    with pd.ExcelWriter(BASE/'hasil_evaluasi.xlsx') as writer:
        known.to_excel(writer,sheet_name='Aktual_vs_prediksi',index=False)
        matrix.to_excel(writer,sheet_name='Confusion_matrix')
        report.to_excel(writer,sheet_name='Metrik')
        pd.DataFrame({'Accuracy':[accuracy_score(a,p)],'N':[len(known)]}).to_excel(writer,sheet_name='Akurasi',index=False)
    known.to_csv(BASE/'hasil_evaluasi.csv',index=False)
    ConfusionMatrixDisplay(cm,display_labels=LABELS).plot(cmap='Blues',xticks_rotation=25)
    plt.tight_layout(); plt.savefig(BASE/'confusion_matrix.png',dpi=200); plt.close()
    print(matrix,report,sep='\n'); print(f'Akurasi: {accuracy_score(a,p):.2%}')
    if set(a)!=set(LABELS): print('PERINGATAN: tidak semua kelas memiliki sampel uji; evaluasi tiga kelas belum lengkap.')

if __name__=='__main__': main()
