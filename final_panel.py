import requests 
import pandas as pd
import folium 
import time 
import webbrowser
from io import StringIO
import tensorflow as tf 
import numpy as np 
from tensorflow.keras.preprocessing import image
import os 
import random

# --- AYARLAR ---
API_KEY = "ade3ef4cdcd613a2806f2ac0938ed644" 
SOURCE = "VIIRS_SNPP_NRT"
COUNTRY = "TUR"
DAYS = "1"
REFRESH_RATE_SECONDS = 600
MODEL_PATH = 'alev_radari_model.h5'
KARAR_ESIGI = 0.50
DATASET_DIR = 'fire_dataset' # Klasör isminin doğru olduğundan emin ol

print("Yapay zeka modeli yükleniyor...")

# 1. MODELİ YÜKLE
try:
    model = tf.keras.models.load_model(MODEL_PATH)
    print("✅ Model Başariyla Yüklendi")
except Exception as e:
    print(f"❌ Model yüklenirken bir hata oluştu: {e} ")
    exit()

# 2. SİMÜLASYON İÇİN RESİMLERİ HAFIZAYA YÜKLE
print("Simülasyon için resim havuzu hazırlanıyor...")
yangin_resimleri = []
normal_resimler = []

try:
    fire_images_path = os.path.join(DATASET_DIR, 'fire_images')
    non_fire_images_path = os.path.join(DATASET_DIR, 'non_fire_images')
    
    # Klasörlerin varlığını kontrol et
    if not os.path.exists(fire_images_path) or not os.path.exists(non_fire_images_path):
        print(f"❌ HATA: '{DATASET_DIR}' klasörü veya alt klasörleri (fire_images, non_fire_images) bulunamadı!")
        print("Lütfen proje klasöründe eğitim setinin olduğundan emin ol.")
        # Hata durumunda boş liste ile devam etmesin diye programı durdurabiliriz veya yedek resim kullanabiliriz
        # Şimdilik uyarı verip devam ediyoruz
    else:
        # HATA DÜZELTİLDİ: Değişken isimleri path olarak güncellendi
        yangin_resimleri = [os.path.join(fire_images_path, f) for f in os.listdir(fire_images_path) if f.endswith(('.jpg', '.png', '.jpeg'))]
        normal_resimler = [os.path.join(non_fire_images_path, f) for f in os.listdir(non_fire_images_path) if f.endswith(('.jpg', '.png', '.jpeg'))]
        
        print(f"✅ {len(yangin_resimleri)} adet yangın, {len(normal_resimler)} adet normal resim havuza eklendi.")

except Exception as e:
    print(f"⚠️ Resim havuzu oluşturulurken hata: {e}")
    print("Simülasyon sınırlı çalışabilir.")

# 3. TAHMİN FONKSİYONU
def tahmin_et_yangini(image_path):
    try:
        # Resim yükle
        img = image.load_img(image_path, target_size=(256,256))
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array /= 255.0
        
        # Tahmin et
        prediction_non_fire = model.predict(img_array, verbose=0)[0][0]
        ihtimal_fire = 1 - prediction_non_fire

        if ihtimal_fire > KARAR_ESIGI:
            return "YANGIN", ihtimal_fire
        else:
            return "NORMAL", ihtimal_fire
            
    except Exception as e:
        return "HATA", 0

# 4. YEREL DOSYA OKUMA
def read_local_file():
    print("📂 Manuel indirilen 'ham_yangin_verisi.csv' dosyası aranıyor...")
    if os.path.exists("ham_yangin_verisi.csv"):
        print("✅ Yerel dosya bulundu ve kullanılıyor!")
        with open("ham_yangin_verisi.csv", "r", encoding="utf-8") as f:
            return f.read()
    else:
        print("❌ HATA: Ne API çalıştı ne de 'ham_yangin_verisi.csv' klasörde bulundu!")
        return None

# 5. VERİ ÇEKME FONKSİYONU
def get_fire_data():
    url = f"https://firms.modaps.eosdis.nasa.gov/api/country/csv/{API_KEY}/{SOURCE}/{COUNTRY}/{DAYS}"
    print(f"[{time.strftime('%H:%M:%S')}] NASA'dan güncel veri çekiliyor...")
    
    try:
        response = requests.get(url, timeout=30)
        
        if response.status_code == 200:
            text_data = response.text
            if len(text_data.strip().splitlines()) <= 1:
                print("⚠️ API verisi boş.")
                return read_local_file()

            if "Feature currently not available" in text_data:
                return read_local_file()
            
            return text_data
        else:
            return read_local_file()
            
    except Exception as e:
        print(f"İnternet hatası: {e}")
        return read_local_file()

# 6. HARİTA OLUŞTURMA
def create_map(fire_data_text):
    if not fire_data_text or len(fire_data_text.strip().splitlines()) <= 1:
        print("❌ Gösterilecek veri yok.")
        return

    try:
        data_io = StringIO(fire_data_text)
        df = pd.read_csv(data_io)

        turkiye_map = folium.Map(location=[39.925533, 32.866287], zoom_start=6)
        
        sayac = 0
        print("Harita işaretleniyor, lütfen bekleyin...")
        
        for _, nokta in df.iterrows():
            try:
                enlem = nokta['latitude']
                boylam = nokta['longitude']
                tarih = nokta['acq_date']
                
                # --- GELİŞMİŞ SİMÜLASYON ---
                # Rastgele: %20 ihtimalle yangın resmi, %80 ihtimalle normal resim seçiyoruz
                # Böylece haritada hem kırmızı hem yeşil noktalar karışık olur
                
                if len(yangin_resimleri) > 0 and len(normal_resimler) > 0:
                    is_fire_simulation = random.choice([True, False, False, False, False]) # 5'te 1 şans
                    
                    if is_fire_simulation:
                        test_image = random.choice(yangin_resimleri) # Listeden rastgele seç
                    else:
                        test_image = random.choice(normal_resimler) # Listeden rastgele seç
                else:
                    # Eğer liste boşsa yedek resimlere dön
                    test_image = 'test_yangin.jpg'
                
                # Tahmin Yap
                if os.path.exists(test_image):
                    sonuc, ihtimal = tahmin_et_yangini(test_image)
                else:
                    sonuc, ihtimal = ("BİLİNMİYOR", 0)

                # Haritaya Ekle
                if sonuc == "YANGIN":
                    icon = folium.Icon(color='red', icon='fire', prefix='fa')
                    popup_text = f""" 
                    <h4>🔥 YANGIN ALARMI</h4>
                    <b>İhtimal:</b> <font color="red">%{ihtimal*100:.2f}</font><br>
                    <b>Tarih:</b> {tarih}<br>
                    """
                else:
                    icon = folium.Icon(color='green', icon='info-sign')
                    popup_text = f""" 
                    <h4>🌲 GÜVENLİ BÖLGE</h4>
                    <b>İhtimal:</b> %{ihtimal*100:.2f}<br>
                    """
                
                folium.Marker(
                    location=[enlem, boylam],
                    icon=icon,
                    popup=folium.Popup(popup_text, max_width=300)
                ).add_to(turkiye_map)
                sayac += 1
                
            except Exception:
                continue 

        turkiye_map.save("final_alev_radari.html")
        print(f"[{time.strftime('%H:%M:%S')}] Harita {sayac} nokta ile kaydedildi.")
        
    except Exception as e:
        print(f"Harita hatası: {e}")

# --- ANA PROGRAM ---
if __name__ == "__main__":
    print("\n🚀 ALEV RADARI FİNAL PANELİ (SİMÜLASYON MODU) BAŞLATILIYOR...")
    
    initial_data = get_fire_data()
    create_map(initial_data)
    
    if os.path.exists("final_alev_radari.html"):
        print("🌍 Harita tarayıcıda açılıyor...")
        webbrowser.open("final_alev_radari.html")
    
    while True:
        print(f"\n⏳ Sistem aktif. {REFRESH_RATE_SECONDS} saniye sonra yenilenecek. (Durdurmak için Ctrl+C)")
        time.sleep(REFRESH_RATE_SECONDS)
        data = get_fire_data()
        create_map(data)