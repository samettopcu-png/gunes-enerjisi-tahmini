import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.base import clone
from src.ortak import HEDEF, HAVA, EK, SEED, veri_yukle, olc, modeller

SEEDLER = [42, 1, 2, 3, 4]
SAAT_PERIYOT = 24
AY_PERIYOT = 12   
DONGU = ['Hour_sin', 'Hour_cos', 'Month_sin', 'Month_cos']


def dongusel_ekle(df):
    df = df.copy()
    df['Hour_sin'] = np.sin(2 * np.pi * df['Hour'] / SAAT_PERIYOT)
    df['Hour_cos'] = np.cos(2 * np.pi * df['Hour'] / SAAT_PERIYOT)
    df['Month_sin'] = np.sin(2 * np.pi * df['Month'] / AY_PERIYOT)
    df['Month_cos'] = np.cos(2 * np.pi * df['Month'] / AY_PERIYOT)
    return df


KUMELER = {'Düz Hour+Month': HAVA + EK, 'Döngüsel sin/cos': HAVA + DONGU}


def main(veri):
    Path('sonuclar').mkdir(exist_ok=True)
    train, test = veri_yukle(veri)
    train, test = dongusel_ekle(train), dongusel_ekle(test)
    print(f'Periyotlar: Hour={SAAT_PERIYOT}, Month={AY_PERIYOT}. Veride Hour yalnız {train.Hour.min()}-{train.Hour.max()} '
          f'(dairenin {100 * (train.Hour.max() - train.Hour.min()) / SAAT_PERIYOT:.0f}% yayı), '
          f'Month {train.Month.min()}-{train.Month.max()} (tam yıl).')

    ham = []
    for kume_ad, kol in KUMELER.items():
        for ad, m0 in modeller().items():
            for s in SEEDLER:
                m = clone(m0)
                if 'random_state' in m.get_params():
                    m.set_params(random_state=s)
                elif s != SEED:
                    continue 
                m.fit(train[kol], train[HEDEF])
                r2, rmse, mae = olc(m, test[kol], test[HEDEF])
                ham.append([ad, kume_ad, s, r2, rmse, mae])
    h = pd.DataFrame(ham, columns=['Model', 'Özellikler', 'seed', 'R2_test', 'RMSE_test', 'MAE_test'])

    s42 = h[h.seed == SEED].drop(columns='seed').round(3)
    print('--- Seed 42 ---'); print(s42.to_string(index=False))
    s42.to_csv('sonuclar/dongusel_karsilastirma.csv', index=False)

    ozet = (h.groupby(['Model', 'Özellikler'])
              .agg(R2_ort=('R2_test', 'mean'), R2_std=('R2_test', 'std'),
                   RMSE_ort=('RMSE_test', 'mean'), MAE_ort=('MAE_test', 'mean'),
                   seed_sayisi=('seed', 'count')).round(4).reset_index())
    print('\n--- 5 seed ortalama (KNN tek seed) ---'); print(ozet.to_string(index=False))
    ozet.to_csv('sonuclar/dongusel_5seed.csv', index=False)

    p = ozet.pivot(index='Model', columns='Özellikler', values='R2_ort')
    p['Fark_R2 (dongusel-duz)'] = (p['Döngüsel sin/cos'] - p['Düz Hour+Month']).round(4)
    print('\n--- R2 farkı ---'); print(p.to_string())


if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('--veri', default='veri')
    main(a.parse_args().veri)
