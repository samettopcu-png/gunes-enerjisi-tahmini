import joblib
import pandas as pd
import streamlit as st

SUTUNLAR = ['Humidity', 'AmbientTemp', 'Wind.Speed', 'Visibility', 'Pressure', 'Cloud.Ceiling', 'Hour', 'Month']

st.title('Güneş paneli güç tahmini')
st.caption('CatBoost, hava + saat + ay sütunlarıyla eğitildi (varsayılan ayar, test R² ≈ 0,66).')

try:
    model = joblib.load('modeller/catboost_hava_saat_ay.pkl')
except FileNotFoundError:
    st.error('Model dosyası yok. Önce "python -m src.gelistirme --veri veri" komutunu çalıştırın.')
    st.stop()

c1, c2 = st.columns(2)
with c1:
    nem = st.slider('Bağıl nem (%)', 0.0, 100.0, 33.0)
    sic = st.slider('Ortam sıcaklığı (°C)', -20.0, 66.0, 30.0)
    ruz = st.slider('Rüzgar hızı', 0, 49, 9)
    gor = st.slider('Görüş mesafesi', 0.0, 10.0, 10.0)
with c2:
    bas = st.slider('Basınç', 780.0, 1030.0, 960.0)
    bulut_yok = st.checkbox('Bulut yok (veride 722 koduyla gösteriliyor)', value=True)
    if bulut_yok:
        bul = 722
    else:
        bul = st.slider('Bulut tavanı yüksekliği', 0, 721, 100)
    saat = st.slider('Saat', 10, 15, 13)
    ay = st.slider('Ay', 1, 12, 7)

X = pd.DataFrame([[nem, sic, ruz, gor, bas, bul, saat, ay]], columns=SUTUNLAR)
st.metric('Tahmini panel gücü (W)', f'{float(model.predict(X)[0]):.2f}')
st.caption('Uyarı: model yalnızca 10:00–15:45 arası, ABD\'deki 12 konumun verisiyle eğitildi. '
           'Bu aralıkların dışında tahmin güvenilir değildir. Birimler (rüzgar, görüş, basınç) '
           'veri setinde açıkça yazmıyor, bizim çıkarımımızdır.')
