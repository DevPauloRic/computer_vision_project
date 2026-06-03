import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# Classes do CIFAR-10
classes = [
    'Avião',
    'Automóvel',
    'Pássaro',
    'Gato',
    'Cervo',
    'Cachorro',
    'Sapo',
    'Cavalo',
    'Navio',
    'Caminhão'
]

# Carregar modelo
model = tf.keras.models.load_model("modelo_cifar10.keras")

st.title("Classificador de Imagens com Deep Learning")
st.write(
    "Envie uma imagem e o modelo tentará classificá-la "
    "entre as categorias do CIFAR-10."
)

arquivo = st.file_uploader(
    "Escolha uma imagem",
    type=["jpg", "jpeg", "png"]
)

if arquivo is not None:

    imagem = Image.open(arquivo)

    st.image(imagem, caption="Imagem enviada")

    imagem = imagem.convert("RGB")
    imagem = imagem.resize((32, 32))

    img_array = np.array(imagem) / 255.0

    img_array = np.expand_dims(img_array, axis=0)

    previsao = model.predict(img_array)

    indice = np.argmax(previsao)

    classe = classes[indice]

    confianca = previsao[0][indice]

    st.subheader("Resultado")

    st.success(
        f"Classe prevista: {classe}"
    )

    st.write(
        f"Confiança: {confianca:.2%}"
    )

    st.subheader("Probabilidades")

    for i, prob in enumerate(previsao[0]):
        st.write(
            f"{classes[i]}: {prob:.2%}"
        )