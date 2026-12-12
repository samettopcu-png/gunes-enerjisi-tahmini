"""Makale tarzı ölçekleme deneyi (makaleye EK kontrol / bizim katkımız).
Makale, normalleştirmeyi bölmeden önce anlatıyor ama "bölmeden önce yaptık" demiyor.
Muhtemel yöntem: StandardScaler tüm veride (train+test) fit edilir.
Bu deney, o yöntemin test R2'yi değiştirip değiştirmediğine bakar.
Yalnız hava sütunları, varsayılan ayarlar.
  A) Bizim yöntem  : modeller() olduğu gibi (KNN'de ölçekleyici yalnız train'e fit edilir)
  B) Makale tarzı  : StandardScaler train+test birleşik veriye fit edilir, sonra modeller eğitilir
Çalıştır:  python -m src.makale_olcekleme --veri veri
Çıktı: sonuclar/makale_olcekleme.csv
"""
import argparse
from pathlib import Path
import pandas as pd
from sklearn.base import clone
from sklearn.preprocessing import StandardScaler
from src.ortak import HEDEF, HAVA, veri_yukle, olc, modeller


def main(veri):
    Path('sonuclar').mkdir(exist_ok=True)
    train, test = veri_yukle(veri)

    # B için: ölçekleyiciyi train+test birlikte fit et
    sc = StandardScaler().fit(pd.concat([train[HAVA], test[HAVA]]))
    Xtr_b = pd.DataFrame(sc.transform(train[HAVA]), columns=HAVA, index=train.index)
    Xte_b = pd.DataFrame(sc.transform(test[HAVA]), columns=HAVA, index=test.index)

    satirlar = []
    for ad, m0 in modeller().items():
        # A) bizim yöntem
        a = clone(m0).fit(train[HAVA], train[HEDEF])
        r2_a, rmse_a, mae_a = olc(a, test[HAVA], test[HEDEF])
        # B) makale tarzı (KNN'de pipeline içindeki ölçekleyiciyi atla, veri zaten ölçekli)
        m_b = clone(m0.steps[-1][1]) if hasattr(m0, 'steps') else clone(m0)
        m_b.fit(Xtr_b, train[HEDEF])
        r2_b, rmse_b, mae_b = olc(m_b, Xte_b, test[HEDEF])
        satirlar.append([ad, r2_a, r2_b, r2_b - r2_a, rmse_a, rmse_b, mae_a, mae_b])

    s = pd.DataFrame(satirlar, columns=['Model', 'R2_bizim', 'R2_makale_tarzi', 'R2_fark',
                                        'RMSE_bizim', 'RMSE_makale_tarzi', 'MAE_bizim', 'MAE_makale_tarzi']).round(4)
    print(s.to_string(index=False))
    print(f"\nEn büyük |R2 farkı| = {s['R2_fark'].abs().max():.4f}")
    s.to_csv('sonuclar/makale_olcekleme.csv', index=False)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--veri', default='veri')
    main(p.parse_args().veri)
