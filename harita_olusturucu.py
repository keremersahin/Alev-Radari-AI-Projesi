import pandas as pd
import folium as fl
import os

print("Yangin verisi okunuyor...")

try:
    # CSV dosyasını okuyoruz
    df = pd.read_csv("ham_yangin_verisi.csv")
    print(f"{len(df)} adet potansiyel yangin bulundu.")

except FileNotFoundError:
    print("HATA: 'ham_yangin_verisi.csv' dosyasi bulunamadi")
    exit()

# --- DİKKAT: Burası artık sol tarafa yaslı (Except bloğunun dışında) ---

print("Harita oluşturuluyor...")

# Haritayı oluştur (Türkiye konumu)
turkiye_haritasi = fl.Map(location=[39.925533, 32.866287], zoom_start=6)

# Verileri haritaya ekle
for index, nokta in df.iterrows():
    enlem = nokta['latitude']
    boylam = nokta['longitude']  # Yazım hatası düzeltildi
    guven = nokta['confidence']
    
    # Popup metni hazırla
    popup_metni = f"Guven: {guven}"

    # Kırmızı noktayı koy
    fl.CircleMarker(
        location=[enlem, boylam],
        radius=5,
        color='red',
        fill=True,
        fill_color='red',
        fill_opacity=0.7,
        popup=popup_metni
    ).add_to(turkiye_haritasi)

# Haritayı kaydet
turkiye_haritasi.save("alev_radari.html")

print("Harita başarıyla oluşturuldu! 'alev_radari.html' dosyasına bakabilirsin.")
