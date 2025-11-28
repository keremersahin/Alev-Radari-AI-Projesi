import tensorflow as tf
from tensorflow.keras.models import Sequential 
from tensorflow.keras.layers import Conv2D,MaxPooling2D,Flatten,Dense,Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os
import matplotlib.pyplot as plt

IMAGE_WIDTH=256
IMAGE_HEIGHT=256
BATCH_SIZE=32
DATASET_DIR='fire_dataset'

train_datagen = ImageDataGenerator(

    rescale=1./255,
    validation_split=0.2,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    horizontal_flip=True
)

train_generator= train_datagen.flow_from_directory(

    DATASET_DIR,
    target_size=(IMAGE_HEIGHT,IMAGE_WIDTH),
    batch_size=BATCH_SIZE,
    class_mode='binary',
    subset='training'

)

validation_generator= train_datagen.flow_from_directory(

    DATASET_DIR,
    target_size=(IMAGE_HEIGHT,IMAGE_WIDTH),
    batch_size=BATCH_SIZE,
    class_mode='binary',
    subset='validation'

)

model= Sequential([

    Conv2D(32,(3,3),activation='relu', input_shape=(IMAGE_HEIGHT,IMAGE_WIDTH,3)),
    MaxPooling2D(2,2),
    Conv2D(64,(3,3), activation='relu'),
    MaxPooling2D(2,2),
    Conv2D(128,(3,3), activation='relu'),
    MaxPooling2D(2,2),

    Flatten(),
    Dense(512,activation='relu'),
    Dropout(0.5),
    Dense(1,activation='sigmoid')
    ])

model.compile(optimizer = 'adam',loss='binary_crossentropy', metrics=['accuracy'])


print("\nModel eğitimi başlıyor... Bu işlem biraz zaman alabilir...")

history=model.fit(train_generator, epochs= 15, validation_data= validation_generator)


model.save('alev_radari_model.h5')

print("\n Eğitim Tamamlandı ve model alev_radari_model.h5 olarak kaydedildi.")

acc= history.history['accuracy']

val_acc= history.history['val_accuracy']

loss= history.history['loss']

val_loss= history.history['val_loss']

epochs_range= range(15)

plt.figure(figsize=(12,6))
plt.subplot(1,2,1)
plt.plot(epochs_range,acc,label='Eğitim Basarisi')
plt.plot(epochs_range, val_acc,label='Doğrulama Basarisi')
plt.legend(loc='lower right')
plt.title('Eğitim ve Doğrulama Basarisi')


plt.subplot(1,2,2)
plt.plot(epochs_range, loss, label='Eğitim Kaybi')
plt.plot(epochs_range, val_loss, label= 'Doğrulama Kaybi')
plt.legend(loc='upper right')
plt.title('Egitim ve Dogrulama Kaybi')
plt.savefig('egitim_grafigi.png')

print("Eğitim grafiği 'eğitim_grafigi.png' içine kaydedildi")











