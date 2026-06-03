import tensorflow as tf
from tensorflow.keras import layers, models

# Carregar dataset CIFAR-10
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()

# Normalizar imagens
x_train = x_train / 255.0
x_test = x_test / 255.0

# Criar modelo CNN
model = models.Sequential([
    layers.Input(shape=(32, 32, 3)),

    layers.Conv2D(32, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(64, (3, 3), activation='relu'),

    layers.Flatten(),

    layers.Dense(64, activation='relu'),

    layers.Dense(10, activation='softmax')
])

# Compilar
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# Treinar
history = model.fit(
    x_train,
    y_train,
    epochs=10,
    validation_data=(x_test, y_test)
)

# Avaliar
loss, accuracy = model.evaluate(x_test, y_test)

print(f"\nAcurácia final: {accuracy:.2%}")

# Salvar modelo
model.save("modelo_cifar10.keras")

print("Modelo salvo com sucesso!")