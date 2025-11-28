import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
import os

# --- DÜZELTME BURADA ---
# Senin klasöründeki dosyanın adı 'alev_radari_model.h5' idi.
# Kodun o dosyayı bulması için ismini buraya doğru yazıyoruz.
MODEL_PATH = 'alev_radari_model.h5' 

IMAGE_WIDTH = 256
IMAGE_HEIGHT = 256
KARAR_ESIGI = 0.50 # Hoca eşiği yükseltmiş (Daha güvenli sonuç için)

print("Yapay zekâ modeli yükleniyor...")
try:
    if os.path.exists(MODEL_PATH):
        model = tf.keras.models.load_model(MODEL_PATH)
        print("✅ Model başarıyla yüklendi.")
    else:
        print(f"❌ HATA: '{MODEL_PATH}' dosyası klasörde bulunamadı!")
        print("Lütfen klasördeki .h5 dosyasının adını kontrol et.")
        exit()
except Exception as e:
    print(f"Model yüklenirken hata oluştu: {e}")
    exit()

def tahmin_et(image_path):
    try:
        # Dosya var mı kontrolü
        if not os.path.exists(image_path):
            print(f"⚠️ Hata: '{image_path}' dosyası bulunamadı.")
            return

        img = image.load_img(image_path, target_size=(IMAGE_HEIGHT, IMAGE_WIDTH))
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array /= 255.0

        # Tahmin (0. eleman Normal, 1. eleman Yangın mantığıyla)
        prediction_non_fire = model.predict(img_array)[0][0]
        ihtimal_fire = 1 - prediction_non_fire

        print(f"\n📸 Test Edilen: {image_path}")
        print(f"🔥 Modelin Hesapladığı Yangın İhtimali: %{ihtimal_fire*100:.2f}")

        # KARAR MEKANİZMASI
        if ihtimal_fire > KARAR_ESIGI:
            print(f"🚨 SONUÇ: YANGIN TESPİT EDİLDİ! (Eşik değeri %{KARAR_ESIGI*100} geçildi)")
            return "YANGIN"
        else:
            print(f"🌲 SONUÇ: GÜVENLİ / YANGIN YOK. (Eşik değeri geçilemedi)")
            return "NORMAL"
            
    except Exception as e:
        print(f"Tahmin sırasında bir hata oluştu: {e}")
        return None

if __name__ == "__main__":
    print("\n--- TEST 1: Yangınlı Görüntü ---")
    tahmin_et('test_yangin.jpg')

    print("\n--- TEST 2: Normal Görüntü ---")
    tahmin_et('test_normal.jpg')