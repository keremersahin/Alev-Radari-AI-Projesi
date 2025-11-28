import requests

API_KEY = "ade3ef4cdcd613a2806f2ac0938ed644" 

SOURCE = "VIIRS_SNPP_NRT"
COUNTRY = "TUR"
DAYS = "1"

# URL'i otomatik oluşturuyoruz
url = f"https://firms.modaps.eosdis.nasa.gov/api/country/csv/{API_KEY}/{SOURCE}/{COUNTRY}/{DAYS}"

print("NASA FIRMS sunucusuna bağlanıyor...")
print(f"İstek gönderilen URL: {url}")

try:
    response = requests.get(url)
    
    # 200 kodu "Başarılı" demektir
    if response.status_code == 200:
        print("\nBağlantı Başarılı! Veri alınıyor...")
        fire_data_text = response.text
        
        # İlk 5 satırı görelim ki için rahat etsin
        print("\n--- ALINAN HAM YANGIN VERİSİ (İlk Kısım) ---")
        print(fire_data_text[:300]) 
        
        # Veriyi dosyaya kaydediyoruz
        with open("ham_yangin_verisi.csv", "w", encoding="utf-8") as file:
            file.write(fire_data_text)
            
        print("\nVeri 'ham_yangin_verisi.csv' dosyasına başarıyla kaydedildi!")
        
    else:
        print(f"\nHata! Durum kodu: {response.status_code}")
        print("Sunucunun cevabı :", response.text)

except Exception as e:
    print(f"Program çalışırken bir hata oluştu: {e}")