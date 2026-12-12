"""Döngüsel saat/ay kodlaması (makaleye EK / bizim katkımız).
Düz Hour+Month ile sin/cos (Hour: 24'lük, Month: 12'lik döngü) karşılaştırılır.
Gürültüyü görmek için 5 farklı seed ile tekrarlanır.
Çalıştır:  python -m src.dongusel --veri veri
Çıktı: sonuclar/dongusel_karsilastirma.csv (seed 42) ve sonuclar/dongusel_5seed.csv
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.base import clone
from src.ortak import HEDEF, HAVA, EK, SEED, veri_yukle, olc, modeller

SEEDLER = [42, 1, 2, 3, 4]
DONGU = ['Hour_sin', 'Hour_cos', 'Month_sin', 'Month_cos']


def dongusel_ekle(df):
    df = df.copy()
    df['Hour_sin'] = np.sin(2 * np.pi * df['Hour'] / 24)
    df['Hour_cos'] = np.cos(2 * np.pi * df['Hour'] / 24)
    df['Month_sin'] = np.sin(2 * np.pi * df['Month'] / 12)
    df['Month_cos'] = np.cos(2 * np.pi * df['Month'] / 12)
    return df


KUMELER = {'Düz Hour+Month': HAVA + EK, 'Döngüsel sin/cos': HAVA + DONGU}


def main(veri):
    Path('sonuclar').mkdir(exist_ok=True)
    train, test = veri_yukle(veri)
    train, test = dongusel_ekle(train), dongusel_ekle(test)

    ham = []
    for kume_ad, kol in KUMELER.items():
        for ad, m0 in modeller().items():
            for s in SEEDLER:
                m = clone(m0)
                if 'random_state' in m.get_params():
                    m.set_params(random_state=s)
                elif s != SEED:
                    continue  # KNN'de rastgelelik yok, tek sefer yeter
                m.fit(train[kol], train[HEDEF])
                r2, rmse, mae = olc(m, test[kol], test[HEDEF])
                ham.append([ad, kume_ad, s, r2, rmse, mae])
    h = pd.DataFrame(ham, columns=['Model', 'Özellikler', 'seed', 'R2_test', 'RMSE_test', 'MAE_test'])

    # 1) seed 42 sonucu (projedeki diğer tablolarla aynı ayar)
    s42 = h[h.seed == SEED].drop(columns='seed').round(3)
    print('--- Seed 42 ---'); print(s42.to_string(index=False))
    s42.to_csv('sonuclar/dongusel_karsilastirma.csv', index=False)

    # 2) 5 seed ortalama ± std
    ozet = (h.groupby(['Model', 'Özellikler'])
              .agg(R2_ort=('R2_test', 'mean'), R2_std=('R2_test', 'std'),
                   RMSE_ort=('RMSE_test', 'mean'), MAE_ort=('MAE_test', 'mean'),
                   seed_sayisi=('seed', 'count')).round(4).reset_index())
    print('\n--- 5 seed ortalama (KNN tek seed) ---'); print(ozet.to_string(index=False))
    ozet.to_csv('sonuclar/dongusel_5seed.csv', index=False)

    # 3) Fark: döngüsel - düz (R2, seed ortalaması)
    p = ozet.pivot(index='Model', columns='Özellikler', values='R2_ort')
    p['Fark_R2 (dongusel-duz)'] = (p['Döngüsel sin/cos'] - p['Düz Hour+Month']).round(4)
    print('\n--- R2 farkı ---'); print(p.to_string())


if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('--veri', default='veri')
    main(a.parse_args().veri)
