
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')  
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import catboost
import shap
from src.ortak import HEDEF, HAVA, EK, veri_yukle, olc, modeller

KUMELER = {'hava': HAVA, 'hava_saat_ay': HAVA + EK}
BAGIMLILIK = {'hava': ['AmbientTemp', 'Humidity'],
              'hava_saat_ay': ['AmbientTemp', 'Humidity', 'Month', 'Hour', 'Cloud.Ceiling']}

MAKALE_SHAP = {'AmbientTemp': 3.22, 'Humidity': 1.04, 'Cloud.Ceiling': 0.97,
               'Pressure': 0.83, 'Wind.Speed': 0.57, 'Visibility': 0.12}


def kume_calistir(kume, train, test):
    kol = KUMELER[kume]
    model = modeller()['CatBoost']
    model.fit(train[kol], train[HEDEF])
    r2, rmse, mae = olc(model, test[kol], test[HEDEF])
    print(f'\n##### {kume} ({len(kol)} girdi) #####')
    print(f'Kontrol: test R2={r2:.3f} RMSE={rmse:.3f} MAE={mae:.3f}')

    X = test[kol]
    sv = shap.TreeExplainer(model)(X)
    p = model.get_all_params()
    bilgi = dict(Kume=kume, Girdi_sayisi=len(kol), Girdiler=' | '.join(kol),
                 Model='CatBoostRegressor', Ayar='varsayılan (ayarsız)', random_state=p.get('random_seed'),
                 iterations=p.get('iterations'), depth=p.get('depth'),
                 learning_rate=round(float(p.get('learning_rate')), 4),
                 Egitim_verisi='train.csv', Egitim_satir=len(train),
                 SHAP_verisi='test.csv (test seti)', SHAP_satir=len(X),
                 Aciklayici='shap.TreeExplainer', SHAP_birimi='W (PolyPwr ile aynı)',
                 Taban_deger_W=round(float(np.mean(sv.base_values)), 3),
                 Test_R2=round(r2, 3), Test_RMSE=round(rmse, 3), Test_MAE=round(mae, 3),
                 shap_surum=shap.__version__, catboost_surum=catboost.__version__)

    onem = pd.DataFrame({
        'Girdi': kol,
        'Ort_mutlak_SHAP_W': np.abs(sv.values).mean(axis=0),
        'Yon_korelasyon': [np.corrcoef(X[c], sv.values[:, i])[0, 1] for i, c in enumerate(kol)],
        'PolyPwr_korelasyon': [train[c].corr(train[HEDEF]) for c in kol],
    }).sort_values('Ort_mutlak_SHAP_W', ascending=False).reset_index(drop=True)
    onem.insert(0, 'Sira', onem.index + 1)
    if kume == 'hava':
        onem['Makale_SHAP_W'] = onem['Girdi'].map(MAKALE_SHAP)
        onem['Makale_sira'] = onem['Makale_SHAP_W'].rank(ascending=False).astype(int)
    onem = onem.round(3)
    print(onem.to_string(index=False))
    onem.to_csv(f'sonuclar/shap_{kume}_onem.csv', index=False)

    plt.figure()
    shap.plots.beeswarm(sv, show=False)
    plt.tight_layout(); plt.savefig(f'sonuclar/shap_{kume}_beeswarm.png', dpi=200, bbox_inches='tight'); plt.close()
    plt.figure()
    shap.plots.bar(sv, show=False)
    plt.tight_layout(); plt.savefig(f'sonuclar/shap_{kume}_bar.png', dpi=200, bbox_inches='tight'); plt.close()
    print(f'Kaydedildi: sonuclar/shap_{kume}_beeswarm.png, shap_{kume}_bar.png, shap_{kume}_onem.csv')

    for girdi in BAGIMLILIK[kume]:
        shap.plots.scatter(sv[:, girdi], show=False)
        plt.ylabel(f'{girdi} için SHAP değeri (W)')
        plt.tight_layout()
        ad = girdi.replace('.', '_')
        plt.savefig(f'sonuclar/shap_{kume}_bagimlilik_{ad}.png', dpi=200, bbox_inches='tight'); plt.close()
    print('Bağımlılık grafikleri:', ', '.join(BAGIMLILIK[kume]))
    return bilgi


def main(veri, kume):
    Path('sonuclar').mkdir(exist_ok=True)
    train, test = veri_yukle(veri)
    bilgiler = [kume_calistir(k, train, test) for k in (list(KUMELER) if kume == 'hepsi' else [kume])]
    pd.DataFrame(bilgiler).to_csv('sonuclar/shap_bilgi.csv', index=False)
    b = bilgiler[0]
    print(f"\nSHAP hesabı: {b['Model']}, {b['Ayar']}, random_state={b['random_state']}, "
          f"eğitim={b['Egitim_satir']} satır, SHAP verisi={b['SHAP_verisi']} ({b['SHAP_satir']} satır)")
    print('Kaydedildi: sonuclar/shap_bilgi.csv')


if __name__ == '__main__':
    a = argparse.ArgumentParser()
    a.add_argument('--veri', default='veri')
    a.add_argument('--kume', default='hepsi', choices=['hava', 'hava_saat_ay', 'hepsi'])
    x = a.parse_args()
    main(x.veri, x.kume)
