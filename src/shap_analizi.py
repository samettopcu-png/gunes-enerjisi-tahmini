"""SHAP analizi (makaleye EK / bizim katkımız).
CatBoost + Hava + Saat + Ay (varsayılan ayar) modelinde hangi girdi tahmine ne kadar katkı veriyor?
Çalıştır:  python -m src.shap_analizi --veri veri
Çıktı: sonuclar/shap_beeswarm.png, sonuclar/shap_bar.png, sonuclar/shap_onem.csv
"""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')  # ekranda pencere açmadan dosyaya kaydet
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from src.ortak import HEDEF, HAVA, EK, veri_yukle, olc, modeller


def main(veri):
    Path('sonuclar').mkdir(exist_ok=True)
    train, test = veri_yukle(veri)
    kol = HAVA + EK

    # Aynı model: ortak.py'deki varsayılan CatBoost, Hava+Saat+Ay
    model = modeller()['CatBoost']
    model.fit(train[kol], train[HEDEF])
    r2, rmse, mae = olc(model, test[kol], test[HEDEF])
    print(f'Kontrol: test R2={r2:.3f} RMSE={rmse:.3f} MAE={mae:.3f} (beklenen R2 ~0.662)')

    # SHAP değerleri TEST seti üzerinde (modelin görmediği veri)
    X = test[kol]
    sv = shap.TreeExplainer(model)(X)

    # Önem tablosu: ortalama |SHAP| (W cinsinden, yani ortalama kaç watt etkiliyor)
    onem = pd.DataFrame({
        'Girdi': kol,
        'Ort_mutlak_SHAP_W': np.abs(sv.values).mean(axis=0),
        # yön: girdi değeri ile SHAP değeri arasındaki korelasyon (+ ise yüksek değer gücü artırıyor)
        'Yon_korelasyon': [np.corrcoef(X[c], sv.values[:, i])[0, 1] for i, c in enumerate(kol)],
        # makaledeki/bizim PolyPwr korelasyonu (tüm train üzerinde)
        'PolyPwr_korelasyon': [train[c].corr(train[HEDEF]) for c in kol],
    }).sort_values('Ort_mutlak_SHAP_W', ascending=False).round(3)
    print(onem.to_string(index=False))
    onem.to_csv('sonuclar/shap_onem.csv', index=False)

    plt.figure()
    shap.plots.beeswarm(sv, show=False)
    plt.tight_layout(); plt.savefig('sonuclar/shap_beeswarm.png', dpi=200, bbox_inches='tight'); plt.close()

    plt.figure()
    shap.plots.bar(sv, show=False)
    plt.tight_layout(); plt.savefig('sonuclar/shap_bar.png', dpi=200, bbox_inches='tight'); plt.close()
    print('Kaydedildi: sonuclar/shap_beeswarm.png, sonuclar/shap_bar.png, sonuclar/shap_onem.csv')


if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('--veri', default='veri')
    main(a.parse_args().veri)
