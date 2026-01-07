# Carga de la red Neuronal BERT + Tinder
from transformers import pipeline
# Interfaz Grafica:
import streamlit as st
# NLP - TF-IDF
import nltk
from nltk import word_tokenize, WordNetLemmatizer
nltk.download('wordnet')
nltk.download('punkt')
nltk.download('stopwords')
from nltk.corpus import stopwords
# Stopwords:
stop_words = set(stopwords.words('english'))
# Data wrangling:
import pandas as pd
import numpy as np
# Objects load
import joblib
import json
# Regular Expressions:
import re
# Uso de GPU si es posible
import torch
device = 0 if torch.cuda.is_available() else -1

@st.cache_resource
def load_neural_network_bert():
    pipe = pipeline("text-classification", model="./modelo_final_tinder_bert", device=device)
    return pipe

@st.cache_resource
def load_logistic_and_vectorizer():
    model = joblib.load('modelo_lr.joblib')
    vectorizer = joblib.load('vectorizer.joblib')
    return model, vectorizer

st.set_page_config(layout='wide',page_title='Sentiment Classifier',page_icon='😍​')
# Carga de BERT como variable global
pipe = load_neural_network_bert()

def normalizer(serie:pd.Series):
    """ Esta Seccion es la mas importante, se limpieraon palabras varias pero se 
    tuvo cuidado de mantener aspectos importantes que reflejen la emocion humana, signos
    de puntuacion, slangs, errores tipograficos."""
   
    # Convertir a minúsculas y quitar espacios extra
    serie = serie.str.lower().str.strip()
    
    # 1. Limpieza selectiva (mantenemos letras, números y puntuación básica)
    # Quitamos solo lo que realmente es ruido, como las 'zzzz' largas
    serie = serie.replace(r'\b[zZ]{2,}\b', '', regex=True)
    
    # Eliminacion de aquello que no cumpla con la siguiente expresion regular
    serie = serie.replace(r'[^a-zA-Z0-9\s]', '', regex=True)

    # 2. Tokenización
    tokens = [word_tokenize(text) for text in serie]

    # 3. Stopwords y Limpieza (EN LUGAR de english_vocab) (Se uso English_Vocab) pero recorto mucha informacion valiosa.
    textos = []
    for element in tokens:
        # Filtramos solo stopwords, pero dejamos palabras desconocidas (pueden ser claves)
        palabras_limpias = [word for word in element if word not in stop_words]
        textos.append(palabras_limpias)
    
    # 4. Lematización
    lemmatizer = WordNetLemmatizer()
    final_strings = [' '.join([lemmatizer.lemmatize(w) for w in pkg]) for pkg in textos]

    return pd.Series(final_strings)

def simple_clean(text):
    # Eliminar URLs (http, https, www)
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    # Eliminar etiquetas HTML (como <br>)
    text = re.sub(r'<.*?>', '', text)
    # Eliminar espacios múltiples resultantes
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def make_tokens_and_lemmas(data:pd.Series):
    lemmas = normalizer(serie=data)
    return lemmas

def logistic_regresion_form():
    entry = st.form(key='logistic_regresion')
    with entry:
        e1 = st.text_input('Review 1')
        e2 = st.text_input('Review 2')
        e3 = st.text_input('Review 3')

    submitted = entry.form_submit_button(label='Submit',key='submit_lr')
    if submitted:
        data = [e1,e2,e3]
        serie = pd.Series(data=data)
        serie = serie[~(serie == '')]
        lemmas = make_tokens_and_lemmas(serie)
        if len(lemmas) == 0:
            st.info('No Reviews In The Form')
        else:
            return lemmas

def neural_prediction(texts:list,bert=pipe):
    reviews = []
    labels = []
    scores = []

    for text in texts:
        result = bert(text)[0]
    
        # ¡Mucho más simple! El modelo ya devuelve el nombre de la etiqueta
        reviews.append(text)
        labels.append(result['label']) 
        scores.append(result['score'])
    
    results = pd.DataFrame(
        data={
            'Review':reviews,
            'Sentiment':labels,
            'Confidence':scores
        }
    )

    st.subheader('Classification')
    st.dataframe(results,hide_index=True)
    st.info('Confidence under 60% may result on wrong predictions')

def logistic_prediction(lemmas:pd.Series,model,vectorizer):
    X = vectorizer.transform(lemmas)
    prediction = pd.Series(model.predict(X))
    prediction = prediction.replace({0:'Bad Review',1:'Good Review'})

    results = pd.DataFrame(
        data={'Your Review Lemmatized':lemmas.values,'Sentiment':prediction.values},
        index=lemmas.index
        )

    st.subheader('Classification')
    st.dataframe(results,hide_index=True)

def neural_network_form():
    entry = st.form(key='neural_network')
    with entry:
        e1 = st.text_input('Review 1')
        e2 = st.text_input('Review 2')
        e3 = st.text_input('Review 3')

    submitted = entry.form_submit_button(label='Submit',key='submit_nn')
    if submitted:
        data = [e1,e2,e3]
        texts = [simple_clean(text) for text in data if text != '']

        return texts

# --- Interfaz ---:
model, vectorizer = load_logistic_and_vectorizer()

st.title(':material/sentiment_very_satisfied: Sentiment Classifier')
st.divider()
with st.expander('About This Project'):
    div1 , div2 = st.columns([0.8,3.2])
    div1.image('tinder_logo.svg',width=450)
    div1.image('store_logo.svg',width=450)
    div2.markdown('''
    ### 📊 Project Overview
    Both **Natural Language Processing (NLP)** models were trained on a dataset of approximately **70,000 Tinder reviews** obtained from the Google Play Store.

    * **Dataset Source:** [Kaggle](TU_LINK_AQUÍ)
    * **Source Code:** [GitHub](TU_LINK_AQUÍ)
    * **Portfolio:** [Notion](TU_LINK_AQUÍ)

    ---

    ### 🧠 Methodology
    Although these models serve as a foundation for sentiment analysis, they are widely used in e-commerce for automated customer feedback processing. 

    > **Note:** Both models were trained exclusively in **English**.

    #### 1. Logistic Regression :material/diagonal_line:
    This statistical model performs **binary classification** (Good/Bad) using the **TF-IDF** (Term Frequency-Inverse Document Frequency) technique to weight word importance.

    #### 2. Transformer BERT :material/neurology:
    A state-of-the-art **Deep Learning** model (`DistilBERT`) capable of **multiclassification** (Good/Neutral/Bad). Unlike traditional models, BERT understands **context** and the relationship between words in a sentence.

    ---

    ### 🛠️ Built With
    This project leverages industry-standard libraries:
    `PyTorch` • `Transformers (Hugging Face)` • `NLTK` • `Scikit-Learn` • `Pandas` • `Re`
    ''')
tab1, tab2 = st.tabs(['Model Playground','Exploratory Data Analysis'],default='Model Playground',width='stretch')
with tab1:
    st.info(':green[Easy To Use:] Type Reviews In The Forms Below Just Like You Do On Play Store')
    col1, col2 = st.columns(2)
    with col1:
        st.subheader('LOGISTIC REGRESSION :material/diagonal_line:')
        lemmas = logistic_regresion_form()
        if isinstance(lemmas,pd.Series):
            logistic_prediction(lemmas=lemmas,model=model,vectorizer=vectorizer)

    with col2:
        st.subheader('TRANSFORMERS - BERT :material/neurology:')
        texts = neural_network_form()
        if isinstance(texts,list):
            neural_prediction(texts=texts)
with tab2:
    col3, col4 = st.columns(2)
    with col3:
        st.image('snap1.png')
        st.markdown("""
### Tinder Scoring During 3 years Of Data

    Data shows a significant concentration of 1-star reviews, indicating a highly skewed distribution. 
    This lack of neutral feedback (2 and 3 stars) suggests a polarized user experience, 
    which is a critical indicator for developers. 
    However, positive reviews still account for approximately one-third of the total dataset. 
    Analyzing these positive sentiments is essential to identify which features and improvements 
    are resonating best with the user base. 
    """)
    with col4:
        st.image('snap2.png')
        st.markdown(
            """
### 📞 Customer Service & Corporate Response Analysis

Our analysis reveals a significant gap in user engagement: the company responds to only $10.8$% of total reviews. 
Of these responses, $25$% are directed toward positive feedback, leaving a large portion of the user base unheard.

Approximately $68$% of negative reviews remain unanswered. 
By leveraging our sentiment models, the company can automatically categorize these 1-star reviews to pinpoint recurring pain points. 
Utilizing a model capable of pattern recognition allows stakeholders to move from manual reading to data-driven decision-making, 
`identifying constant technical issues or feature flaws in real-time`.
    """)
    cut1, cut2 = st.columns([1,5])
    cut1.image('sad_face.svg',width=180)
    cut1.image('happy_face.svg',width=180)
    cut2.image('snap3.png')
    st.markdown("""
### 📈 Sentiment Trends Over Time
Over the last two years, we have observed a promising trend: `a steady decrease in the volume of Negative Reviews`. 
This suggests that much of the critical feedback was concentrated in 2023 and early 2024.

Interestingly, while overall review volume has shifted, Positive Reviews have shown more resilience, 
diminishing at a much slower rate than negative ones. However, this data raises a strategic question: 
`Is the app truly improving, or are dissatisfied users simply leaving the platform without leaving feedback?` 
To reach a definitive conclusion, this sentiment data must be correlated with User Retention and Churn Rate metrics.
""")