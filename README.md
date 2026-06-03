# Classificador de Imagens CIFAR-10

Um projeto de aprendizado profundo que treina um modelo de Rede Neural Convolucional (CNN) para classificar imagens em 10 categorias diferentes. Inclui uma interface web interativa usando Streamlit.

## 📋 Descrição

Este projeto implementa:
- **Modelo CNN** treinado no dataset CIFAR-10
- **Interface Streamlit** para fazer previsões em tempo real
- Suporte para upload de imagens em JPG, JPEG e PNG

### Classes Suportadas
1. Avião
2. Automóvel
3. Pássaro
4. Gato
5. Cervo
6. Cachorro
7. Sapo
8. Cavalo
9. Navio
10. Caminhão

## 🏗️ Estrutura do Projeto

```
├── treinar_modelo.py          # Script para treinar o modelo
├── app.py                      # Aplicação Streamlit
├── modelo_cifar10.keras        # Modelo treinado
└── README.md                   # Este arquivo
```

## 🚀 Como Usar

### 1. Instalação

Crie um ambiente virtual e instale as dependências:

```bash
# Criar ambiente virtual
python -m venv venv

# Ativar ambiente virtual
# No Windows:
venv\Scripts\activate
# No macOS/Linux:
source venv/bin/activate

# Instalar dependências
pip install tensorflow streamlit pillow numpy
```

### 2. Treinar o Modelo (Opcional)

Se quiser retreinar o modelo com o dataset CIFAR-10:

```bash
python treinar_modelo.py
```

**Nota:** Este processo pode levar alguns minutos dependendo da sua GPU/CPU.

### 3. Executar a Aplicação

Inicie a interface web Streamlit:

```bash
streamlit run app.py
```

A aplicação abrirá automaticamente em `http://localhost:8501`

## 📊 Características do Modelo

- **Arquitetura:** Rede Neural Convolucional (CNN)
- **Camadas:**
  - 3 camadas convolucionais com ativação ReLU
  - 2 camadas de Max Pooling
  - Camada Flatten
  - 2 camadas densas (Dense)
  - Saída com softmax para 10 classes

- **Hiperparâmetros:**
  - Epochs: 10
  - Optimizer: Adam
  - Loss: Sparse Categorical Crossentropy
  - Métrica: Accuracy

## 💻 Como Usar a Aplicação

1. Abra a aplicação Streamlit
2. Clique em "Escolha uma imagem"
3. Selecione uma imagem (JPG, JPEG ou PNG)
4. A imagem será redimensionada para 32x32 pixels (tamanho do CIFAR-10)
5. O modelo fará a previsão e mostrará:
   - A classe prevista
   - Confiança da previsão (percentual)
   - Probabilidades para todas as 10 classes

## 📦 Dependências

- Python 3.7+
- TensorFlow/Keras
- Streamlit
- Pillow (PIL)
- NumPy

## ⚠️ Observações Importantes

- O modelo foi treinado com imagens 32x32 em cores RGB
- Imagens carregadas serão automaticamente redimensionadas para este formato
- A normalização é feita dividindo os pixels por 255.0
- Maior confiança não garante que a previsão está correta

## 📈 Desempenho

O modelo alcança aproximadamente **70-75%** de acurácia no conjunto de teste, sendo adequado para fins educacionais e demonstrações.

## 🔄 Retreinamento

Para retreinar o modelo com diferentes parâmetros, edite `treinar_modelo.py` e ajuste:
- `epochs` - número de épocas
- Número de filtros nas camadas Conv2D
- Tamanho e stride dos kernels
- Taxa de aprendizado do optimizer

## 📝 Licença

Projeto educacional.

---

**Desenvolvido com TensorFlow e Streamlit** ✨
