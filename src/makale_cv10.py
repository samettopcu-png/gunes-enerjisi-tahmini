"""Makale gibi 10 katlı çapraz doğrulama + geniş arama (Grid ve Bayesian).
Sadece hava girdileri, %70/%30 bölme (train.csv / test.csv), random_state 42.
Çalıştır:  python -m src.makale_cv10 --veri veri
Çıktı: sonuclar/makale_cv10.csv  (makale Tablo 4 ile karşılaştırmak için)
Not: GB ve CatBoost için yavaştır; --hizli verirsen daha küçük arama yapar.
"""
import argparse
import time
from pathlib import Path
import optuna
import pandas as pd
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score
from src.ortak import HEDEF, HAVA, SEED, veri_yukle, olc, modeller

optuna.logging.set_verbosity(optuna.logging.WARNING)

# Grid Search: her model için orta genişlikte ızgara
GRID = {
    'GB': {'n_estimators': [100, 300], 'learning_rate': [0.05, 0.1], 'max_depth': [3, 5]},
    'XGBoost': {'n_estimators': [100, 300], 'learning_rate': [0.05, 0.1], 'max_depth': [4, 6, 8]},
    'KNN': {'kneighborsregressor__n_neighbors': [3, 5, 7, 11, 15, 21],
            'kneighborsregressor__weights': ['uniform', 'distance']},
    'LightGBM': {'n_estimators': [200, 500], 'learning_rate': [0.03, 0.1], 'num_leaves': [15, 31, 63]},
    'CatBoost': {'iterations': [300, 800], 'learning_rate': [0.03, 0.1], 'depth': [4, 6, 8]},
}


def bayes_parametre(ad, t):
    if ad == 'GB':
        return dict(n_estimators=t.suggest_int('n_estimators', 100, 500),
                    learning_rate=t.suggest_float('learning_rate', 0.01, 0.3, log=True),
                    max_depth=t.suggest_int('max_depth', 2, 8))
    if ad == 'XGBoost':
        return dict(n_estimators=t.suggest_int('n_estimators', 100, 600),
                    learning_rate=t.suggest_float('learning_rate', 0.01, 0.3, log=True),
                    max_depth=t.suggest_int('max_depth', 3, 10))
    if ad == 'KNN':
        return dict(kneighborsregressor__n_neighbors=t.suggest_int('n_neighbors', 2, 40),
                    kneighborsregressor__weights=t.suggest_categorical('weights', ['uniform', 'distance']))
    if ad == 'LightGBM':
        return dict(n_estimators=t.suggest_int('n_estimators', 100, 800),
                    learning_rate=t.suggest_float('learning_rate', 0.01, 0.3, log=True),
                    num_leaves=t.suggest_int('num_leaves', 8, 128))
    return dict(iterations=t.suggest_int('iterations', 200, 1000),
                learning_rate=t.suggest_float('learning_rate', 0.01, 0.3, log=True),
                depth=t.suggest_int('depth', 3, 9))


def main(veri, deneme, hizli, secilen=None):
    Path('sonuclar').mkdir(exist_ok=True)
    train, test = veri_yukle(veri)
    Xtr, ytr, Xte, yte = train[HAVA], train[HEDEF], test[HAVA], test[HEDEF]
    kf = KFold(n_splits=10, shuffle=True, random_state=SEED)
    satirlar = []
    for ad, taban in modeller().items():
        if secilen and ad not in secilen:
            continue
        # --- Grid Search (10 katlı)
        t0 = time.time()
        g = GRID[ad]
        if hizli:
            g = {k: v[:2] for k, v in g.items()}
        gs = GridSearchCV(taban, g, cv=kf, scoring='r2', n_jobs=-1).fit(Xtr, ytr)
        r2, rmse, mae = olc(gs.best_estimator_, Xte, yte)
        satirlar.append([ad, 'Grid (10 kat)', round(gs.best_score_, 3), r2, rmse, mae, str(gs.best_params_)])
        print(ad, 'Grid', round(r2, 3), f'{time.time()-t0:.0f} sn', flush=True)

        # --- Bayesian (Optuna TPE, 10 katlı)
        t0 = time.time()

        def hedef(t):
            m = modeller()[ad].set_params(**bayes_parametre(ad, t))
            return cross_val_score(m, Xtr, ytr, cv=kf, scoring='r2', n_jobs=-1).mean()

        cal = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=SEED))
        cal.optimize(hedef, n_trials=deneme)
        en = modeller()[ad].set_params(**bayes_parametre(ad, optuna.trial.FixedTrial(cal.best_params)))
        en.fit(Xtr, ytr)
        r2, rmse, mae = olc(en, Xte, yte)
        satirlar.append([ad, f'Bayesian (10 kat, {deneme} deneme)', round(cal.best_value, 3), r2, rmse, mae, str(cal.best_params)])
        print(ad, 'Bayesian', round(r2, 3), f'{time.time()-t0:.0f} sn', flush=True)

    s = pd.DataFrame(satirlar, columns=['Model', 'Ayar', 'CV10_R2', 'R2_test', 'RMSE_test', 'MAE_test', 'En_iyi_parametre'])
    s[['R2_test', 'RMSE_test', 'MAE_test']] = s[['R2_test', 'RMSE_test', 'MAE_test']].round(3)
    print(s.drop(columns='En_iyi_parametre'))
    s.to_csv('sonuclar/makale_cv10' + ('_' + '_'.join(secilen) if secilen else '') + '.csv', index=False)


if __name__ == '__main__':
    a = argparse.ArgumentParser()
    a.add_argument('--veri', default='veri')
    a.add_argument('--deneme', type=int, default=30)
    a.add_argument('--hizli', action='store_true')
    a.add_argument('--model', nargs='*', help='Sadece bu modeller: GB XGBoost KNN LightGBM CatBoost')
    x = a.parse_args()
    main(x.veri, x.deneme, x.hizli, x.model)
