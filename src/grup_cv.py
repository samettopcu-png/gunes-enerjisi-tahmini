"""Yeni konum testi (makaleye EK / bizim katkımız).
Konuma göre gruplu 5 katlı CV (GroupKFold): her katta bazı konumlar tamamen test tarafında kalır,
yani model o konumu eğitimde HİÇ görmez. 5 model, iki girdi kümesi.
Veri: train + test birleştirilir (21.045 satır), çünkü bölme konuma göre yapılıyor.
Çalıştır:  python -m src.grup_cv --veri veri
Çıktı: sonuclar/grup_cv_ozet.csv, sonuclar/grup_cv_kat_detay.csv, sonuclar/grup_cv_konum_hata.csv
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.model_selection import GroupKFold
from src.ortak import HEDEF, HAVA, EK, veri_yukle, modeller

KUMELER = {'Yalnız hava': HAVA, 'Hava + Saat + Ay': HAVA + EK}
KAT = 5


def main(veri):
    Path('sonuclar').mkdir(exist_ok=True)
    train, test = veri_yukle(veri)
    d = pd.concat([train, test], ignore_index=True)
    y, grup = d[HEDEF], d['Location']
    kat_listesi = list(GroupKFold(n_splits=KAT).split(d, y, grup))

    print('Katlarda test tarafında kalan konumlar:')
    for i, (_, b) in enumerate(kat_listesi, 1):
        print(f'  Kat {i}: {sorted(grup.iloc[b].unique())}  ({len(b)} satır)')

    detay, ozet, konum_hata = [], [], []
    for kume_ad, kol in KUMELER.items():
        for ad, m0 in modeller().items():
            tahmin = np.zeros(len(d))
            kat_r2 = []
            for i, (a, b) in enumerate(kat_listesi, 1):
                m = clone(m0).fit(d.iloc[a][kol], y.iloc[a])
                p = m.predict(d.iloc[b][kol])
                tahmin[b] = p
                r2 = r2_score(y.iloc[b], p)
                kat_r2.append(r2)
                detay.append([ad, kume_ad, i, r2,
                              float(np.sqrt(mean_squared_error(y.iloc[b], p))),
                              mean_absolute_error(y.iloc[b], p)])
            ozet.append([ad, kume_ad, np.mean(kat_r2), np.std(kat_r2),
                         r2_score(y, tahmin),
                         float(np.sqrt(mean_squared_error(y, tahmin))),
                         mean_absolute_error(y, tahmin)])
            # konum bazlı hata (adım 5 için de kullanılacak): her konum kendi katında hiç görülmedi
            for k in grup.unique():
                i = (grup == k).values
                konum_hata.append([ad, kume_ad, k, int(i.sum()), r2_score(y[i], tahmin[i]),
                                   float(np.sqrt(mean_squared_error(y[i], tahmin[i]))),
                                   mean_absolute_error(y[i], tahmin[i])])
            print(f'{kume_ad:18s} {ad:9s} kat-ortalama R2 = {np.mean(kat_r2):.3f}')

    o = pd.DataFrame(ozet, columns=['Model', 'Özellikler', 'R2_kat_ort', 'R2_kat_std',
                                     'R2_havuz', 'RMSE_havuz', 'MAE_havuz']).round(3)
    pd.DataFrame(detay, columns=['Model', 'Özellikler', 'Kat', 'R2', 'RMSE', 'MAE']).round(3) \
        .to_csv('sonuclar/grup_cv_kat_detay.csv', index=False)
    pd.DataFrame(konum_hata, columns=['Model', 'Özellikler', 'Konum', 'Satir', 'R2', 'RMSE', 'MAE']).round(3) \
        .to_csv('sonuclar/grup_cv_konum_hata.csv', index=False)
    o.to_csv('sonuclar/grup_cv_ozet.csv', index=False)

    print('\n=== ÖZET (R2_kat_ort: 5 katın ortalaması, projedeki önceki sayılarla aynı yöntem) ===')
    print(o.to_string(index=False))
    p = o.pivot(index='Model', columns='Özellikler', values='R2_kat_ort')
    p['Artis'] = (p['Hava + Saat + Ay'] - p['Yalnız hava']).round(3)
    print('\n=== Hour+Month eklenince yeni-konum R2 değişimi ===')
    print(p.to_string())


if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('--veri', default='veri')
    main(a.parse_args().veri)
