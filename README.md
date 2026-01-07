# NLP-Classification-Model-Tinder-Reviews
## 💬 A comparison of two NLP models designed to classify user reviews based on sentiment.

### 😍 Sentiment Classifier: Tinder App Reviews

**Tecnologias**

![Static Badge](https://img.shields.io/badge/Scikit--Learn-gray?style=flat&logo=scikit-learn&logoColor=white&labelColor=black)
![Static Badge](https://img.shields.io/badge/Pandas-gray?style=flat&logo=pandas&logoColor=white&labelColor=black)
![Static Badge](https://img.shields.io/badge/Docker-gray?style=flat&logo=docker&logoColor=white&labelColor=black)
![Static Badge](https://img.shields.io/badge/Hugging%20Face-gray?style=flat&logo=hugging%20face&&logoColor=white&labelColor=black)
![Static Badge](https://img.shields.io/badge/Streamlit-gray?style=flat&logo=streamlit&logoColor=white&labelColor=black)
![Static Badge](https://img.shields.io/badge/Python-gray?style=flat&logo=python&logoColor=white&labelColor=black)
![Static Badge](https://img.shields.io/badge/Jupyter%20Notebook-gray?style=flat&logo=jupyter&logoColor=white&labelColor=black)
![Static Badge](https://img.shields.io/badge/PyTorch-gray?logo=pytorch&logoColor=white&labelColor=black)
![Static Badge](https://img.shields.io/badge/Matplotlib-black)
![Static Badge](https://img.shields.io/badge/Seaborn-black)

![Image Alt](https://github.com/AeroGenCreator/NLP-Classification-Model-Tinder-Reviews/blob/main/Cover.png)

Este proyecto es una aplicación de procesamiento de lenguaje natural (NLP) diseñada para clasificar y analizar el sentimiento de las reseñas de usuarios de Tinder. Compara dos enfoques distintos: un modelo estadístico clásico y un modelo de Deep Learning de vanguardia.

🚀 [Ver Demo en Hugging Face Spaces](https://huggingface.co/spaces/Andres-AeroGenCreator/NLP-SentimentClassifier), 📑 [Mi Portafolio en Notion](https://fringe-edge-3f8.notion.site/Andr-s-L-pez-M-Data-Science-Portafolio-2ca8851a844d80d0b61bd0c7b20a65f2)

### 📋 Resumen del Proyecto

El objetivo principal fue transformar más de 70,000 reseñas crudas de la Google Play Store en insights accionables para la toma de decisiones. El proyecto abarca desde el análisis exploratorio de datos (EDA) hasta el despliegue de modelos comparativos.

### 🧠 Modelos Utilizados

1. Regresión Logística (ML Clásico)

        - Técnica: Representación de texto mediante TF-IDF.
        - Enfoque: Clasificación binaria (Good/Bad).
        - Preprocesamiento: Limpieza profunda de caracteres especiales, eliminación de stopwords y
          lematización para reducir la dimensionalidad.
        - Ventaja: Alta interpretabilidad y velocidad de respuesta.

3. Transformer BERT - `Distil BERT` (Deep Learning)
    
        - Técnica: Modelo basado en la arquitectura Transformer.
        - Enfoque: Multiclasificación (Good/Neutral/Bad).
        - Ventaja: Capacidad nativa para comprender el contexto y las relaciones semánticas
          entre palabras, permitiendo una clasificación mucho más precisa de la ironía o la frustración humana.

### 📊 Hallazgos del EDA (Insights)

    - Polarización: Se identificó una alta concentración de reseñas de 1 estrella, 
      con una notable ausencia de opiniones neutras.
    - Atención al Cliente: Solo el 10.8% de las reseñas reciben respuesta corporativa, 
      dejando un 68% de reseñas críticas sin atención.
    - Tendencia Temporal: Se observó una disminución en la frecuencia de reseñas negativas durante 2024, 
      planteando una duda estratégica sobre la retención de usuarios vs. la mejora del producto.

### 📂 Estructura del Repositorio

  - app.py: Aplicación principal de Streamlit.

  - modelo_lr.joblib: Modelo de Regresión Logística serializado.

  - vectorizer.joblib: Vectorizador TF-IDF.

  - modelo_final_tinder_bert/: Pesos y configuración de la red neuronal.

  - Dockerfile: Configuración para la contenedorización del proyecto.

### 🛠️ Instalación Local

Si deseas correr el proyecto en tu máquina:

1. Clona el repositorio:

       git clone https://github.com/AeroGenCreator/NLP-Classification-Model-Tinder-Reviews

2. Descarga la carpeta:

       modelo_final_tinder_bert
[BERT-Entrenado Para este proyecto](https://huggingface.co/spaces/Andres-AeroGenCreator/NLP-SentimentClassifier/tree/main)

3. Instala las dependencias:

       pip install -r requirements.txt

4. Corre la app:

       streamlit run app.py

### Contacto

Si tienes alguna duda o quieres conectar para colaborar, puedes encontrarme en:

🤝 [Mi LinkedIn](https://linkedin.com/in/andres-lopez-mendoza)
