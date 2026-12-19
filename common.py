from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import os
BASE=Path(__file__).resolve().parent
LABELS=['Normal','Kurang_Sesuai','Tidak_Normal']
FEATURES=['R','G','B']
EXT={'.jpg','.jpeg','.png','.bmp','.webp'}
MODE=os.getenv('ROI_MODE','auto').lower()

def images(folder):
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in EXT)

def auto_mask(image):
    h,w=image.shape[:2]
    hsv=cv2.cvtColor(image,cv2.COLOR_BGR2HSV)
    seed=cv2.inRange(hsv,np.array([3,125,35]),np.array([45,255,255]))
    k=max(3,int(min(h,w)*.012)//2*2+1)
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k))
    seed=cv2.morphologyEx(seed,cv2.MORPH_CLOSE,kernel)
    seed=cv2.morphologyEx(seed,cv2.MORPH_OPEN,kernel)
    contours,_=cv2.findContours(seed,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    candidates=[]
    for c in contours:
        a=cv2.contourArea(c)
        x,y,rw,rh=cv2.boundingRect(c)
        if not .005*h*w<a<.35*h*w or min(rw,rh)/max(rw,rh)<.45: continue
        if x==0 or y==0 or x+rw>=w or y+rh>=h: continue
        candidates.append(c)
    if not candidates: return None
    c=max(candidates,key=cv2.contourArea)
    mask=np.zeros((h,w),np.uint8)
    # Fill enclosed dark areas; do not threshold individual pixels for RGB.
    cv2.drawContours(mask,[c],-1,255,cv2.FILLED)
    return mask

def manual_mask(image):
    h,w=image.shape[:2]; s=min(1100/w,750/h,1)
    dw,dh=max(1,round(w*s)),max(1,round(h*s))
    x,y,rw,rh=cv2.selectROI('Pilih ROI - ENTER / C batal',cv2.resize(image,(dw,dh)),False,True)
    cv2.destroyAllWindows()
    if not rw or not rh: return None
    mask=np.zeros((h,w),np.uint8)
    mask[int(y*h/dh):int(np.ceil((y+rh)*h/dh)),int(x*w/dw):int(np.ceil((x+rw)*w/dw))]=255
    return mask

def save_validation(pixels, destination):
    # Exact pixel multiset: no padding, no resizing, no background.
    from math import isqrt
    n=len(pixels)
    width=isqrt(n)
    while n % width:
        width-=1
    packed=pixels.reshape(n//width,width,3)
    ok, encoded=cv2.imencode('.png',packed)
    if not ok: raise RuntimeError('Gagal membuat PNG validasi')
    encoded.tofile(destination)
    if max(packed.shape[:2])>8192:
        print('Catatan: PNG validasi sangat panjang; website mungkin tidak mendukung ukurannya:',destination.name)

def extract(path,output):
    image=cv2.imdecode(np.fromfile(path,dtype=np.uint8),cv2.IMREAD_COLOR)
    if image is None: return None
    mask=None if MODE=='manual' else auto_mask(image)
    mode='Auto'
    if MODE=='review' and mask is not None:
        preview=image.copy(); cs,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(preview,cs,-1,(0,255,0),3)
        s=min(1000/image.shape[1],700/image.shape[0],1)
        cv2.imshow('ENTER terima / M manual / lainnya lewati',cv2.resize(preview,None,fx=s,fy=s)); key=cv2.waitKey(0)&255; cv2.destroyAllWindows()
        if key==ord('m'): mask=None
        elif key not in (10,13,32): return None
    if mask is None:
        if MODE=='auto': print('ROI gagal:',path.name,'- gunakan mode review/manual'); return None
        mask=manual_mask(image); mode='Manual'
    if mask is None or not np.any(mask): return None
    # Normalized masked blur avoids mixing white/background into ROI.
    weights=(mask>0).astype(np.float32)
    denom=cv2.GaussianBlur(weights,(5,5),0)
    numerator=cv2.GaussianBlur(image.astype(np.float32)*weights[:,:,None],(5,5),0)
    blur=np.clip(np.rint(numerator/np.maximum(denom[:,:,None],1e-8)),0,255).astype(np.uint8)
    rgb=cv2.cvtColor(blur,cv2.COLOR_BGR2RGB)
    r,g,b=rgb[mask>0].mean(axis=0)
    x,y,w,h=cv2.boundingRect(mask); ys,xs=np.where(mask>0); idx=np.argmin((xs-xs.mean())**2+(ys-ys.mean())**2); cx,cy=int(xs[idx]),int(ys[idx]); pr,pg,pb=map(int,rgb[cy,cx])
    overlay=image.copy(); cs,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE); cv2.drawContours(overlay,cs,-1,(0,255,0),3)
    cv2.putText(overlay,f'{mode} RGB {r:.1f}, {g:.1f}, {b:.1f}',(20,40),cv2.FONT_HERSHEY_SIMPLEX,.8,(0,100,0),2)
    output.mkdir(parents=True, exist_ok=True)

    for prefix, img in [
        ('Scan_', overlay),
        ('Mask_', mask),
        ('ROI_', cv2.bitwise_and(image, image, mask=mask)[y:y+h, x:x+w]),
        ('Blur_', cv2.bitwise_and(blur, blur, mask=mask)[y:y+h, x:x+w])
    ]:
        success, encoded = cv2.imencode('.png', img)

        if not success:
            raise RuntimeError('Gagal encoding gambar')

        destination = output / (prefix + path.name + '.png')
        destination.write_bytes(encoded.tobytes())

    save_validation(blur[mask > 0], output / ('Validasi_' + path.name + '.png'))
    return dict(Gambar=path.name,R=r,G=g,B=b,HEX=f'#{round(r):02X}{round(g):02X}{round(b):02X}',Mode_ROI=mode,Jumlah_Piksel=int(weights.sum()),X_ROI=x,Y_ROI=y,Lebar=w,Tinggi=h,Piksel_X=cx-x,Piksel_Y=cy-y,Piksel_R=pr,Piksel_G=pg,Piksel_B=pb)

def save(df,name):
    df.to_csv(BASE/(name+'.csv'),index=False); df.to_excel(BASE/(name+'.xlsx'),index=False)
