"""Konum bazlı hata analizi (makaleye EK / bizim katkımız).
Gruplu 5 katlı CV (grup_cv.py ile aynı katlar) ile her konum için modelin HİÇ görmediği konumdaki hatası:
R2, RMSE, MAE ve sapma (bias = ortalama tahmin - ortalama gerçek). Sapma eksi ise model düşük tahmin ediyor.
Model: CatBoost ve GB, Hava + Saat + Ay.
Çalıştır:  python -m src.konum_hata --veri veri
Çıktı: sonuclar/konum_hata_analizi.csv, sonuclar/konum_hata_r2.png, sonuclar/konum_hata_sapma.png
"""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.model_selection import GroupKFold
from src.ortak import HEDEF, HAVA, EK, veri_yukle, modeller

KOL = HAVA + EK
MODELLER = ['CatBoost', 'GB']


def main(veri):
    Path('sonuclar').mkdir(exist_ok=True)
    train, test = veri_yukle(veri)
    d = pd.concat([train, test], ignore_index=True)
    y, grup = d[HEDEF], d['Location']
    katlar = list(GroupKFold(n_splits=5).split(d, y, grup))

    satirlar = []
    for ad in MODELLER:
        m0 = modeller()[ad]
        tahmin = np.zeros(len(d))
        for a, b in katlar:
            tahmin[b] = clone(m0).fit(d.iloc[a][KOL], y.iloc[a]).predict(d.iloc[b][KOL])
        for k in grup.unique():
            i = (grup == k).values
            gercek, tah = y[i], tahmin[i]
            satirlar.append([ad, k, int(i.sum()), int(d.loc[i, 'Altitude'].iloc[0]),
                             gercek.mean(), gercek.std(), tah.mean() - gercek.mean(),
                             r2_score(gercek, tah),
                             float(np.sqrt(mean_squared_error(gercek, tah))),
                             mean_absolute_error(gercek, tah)])
    t = pd.DataFrame(satirlar, columns=['Model', 'Konum', 'Satir', 'Rakim_m', 'Gercek_ort_W', 'Gercek_std_W',
                                         'Sapma_W', 'R2', 'RMSE', 'MAE']).round(3)
    t.to_csv('sonuclar/konum_hata_analizi.csv', index=False)
    for ad in MODELLER:
        print(f'\n=== {ad} (Hava+Saat+Ay), R2 sırasına göre ===')
        print(t[t.Model == ad].drop(columns='Model').sort_values('R2').to_string(index=False))

    # Grafik 1: konum başına R2 (CatBoost)
    c = t[t.Model == 'CatBoost'].sort_values('R2')
    plt.figure(figsize=(8, 4.5))
    plt.barh(c['Konum'], c['R2'], color='#2a6fb0')
    plt.axvline(0, color='k', lw=0.8)
    plt.xlabel('R² (modelin hiç görmediği konum, CatBoost, Hava+Saat+Ay)')
    plt.tight_layout(); plt.savefig('sonuclar/konum_hata_r2.png', dpi=200); plt.close()

    # Grafik 2: sapma (tahmin - gerçek ortalama)
    c = c.sort_values('Sapma_W')
    plt.figure(figsize=(8, 4.5))
    plt.barh(c['Konum'], c['Sapma_W'], color=np.where(c['Sapma_W'] < 0, '#c0392b', '#27ae60'))
    plt.axvline(0, color='k', lw=0.8)
    plt.xlabel('Sapma (ortalama tahmin − ortalama gerçek, W). Eksi = düşük tahmin')
    plt.tight_layout(); plt.savefig('sonuclar/konum_hata_sapma.png', dpi=200); plt.close()
    print('\nKaydedildi: sonuclar/konum_hata_analizi.csv, konum_hata_r2.png, konum_hata_sapma.png')


if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('--veri', default='veri')
    main(a.parse_args().veri)
