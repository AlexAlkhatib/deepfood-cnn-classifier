# ============================================================
# 🍽️ DEEP FOOD - APPLICATION STREAMLIT
# Classification d'images alimentaires avec EfficientNetV2B0
# ============================================================

import streamlit as st
import tensorflow as tf
import tensorflow_datasets as tfds
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
import tempfile
import os


# ============================================================
# 1. CONFIGURATION DE LA PAGE
# ============================================================

st.set_page_config(
    page_title="Deep Food",
    page_icon="🍽️",
    layout="wide"
)

st.title("🍽️ Deep Food")
st.subheader("Reconnaissance intelligente des plats")

st.write(
    "Importe une photo d'un plat pour identifier "
    "la catégorie alimentaire grâce au Deep Learning."
)


# ============================================================
# 2. CHARGEMENT DES 101 CLASSES FOOD-101
# ============================================================

@st.cache_data
def get_class_names():

    # Récupération des noms de classes dans Food-101
    builder = tfds.builder("food101")

    return builder.info.features["label"].names


# ============================================================
# 3. CHARGEMENT DU MODÈLE
# ============================================================

@st.cache_resource
def load_model(model_bytes):

    # Keras charge le modèle à partir d'un fichier temporaire
    temp_file = tempfile.NamedTemporaryFile(
        suffix=".keras",
        delete=False
    )

    try:
        temp_file.write(model_bytes)
        temp_file.close()

        model = tf.keras.models.load_model(
            temp_file.name,
            compile=False
        )

    finally:
        if os.path.exists(temp_file.name):
            os.remove(temp_file.name)

    return model


# ============================================================
# 4. PRÉTRAITEMENT DE L'IMAGE
# ============================================================

def preprocess_image(image):

    # Conversion en RGB
    image = image.convert("RGB")

    # Redimensionnement à 224 x 224
    image = image.resize((224, 224))

    # Conversion en tableau NumPy
    image_array = np.array(image, dtype=np.float32)

    # Ajout de la dimension du batch
    image_array = np.expand_dims(image_array, axis=0)

    # IMPORTANT :
    # Le modèle EfficientNetV2B0 du notebook utilise
    # le prétraitement intégré de Keras.
    # On conserve donc les pixels entre 0 et 255.

    return image_array


# ============================================================
# 5. EFFECTUER UNE PRÉDICTION
# ============================================================

def predict_food(model, image, class_names):

    # Préparation de l'image
    processed_image = preprocess_image(image)

    # Prédiction du modèle
    predictions = model.predict(
        processed_image,
        verbose=0
    )[0]

    # Classe avec la probabilité la plus élevée
    predicted_index = int(np.argmax(predictions))

    predicted_class = class_names[predicted_index]

    confidence = float(predictions[predicted_index]) * 100

    # Top 5 des prédictions
    top_indices = np.argsort(predictions)[-5:][::-1]

    top_results = pd.DataFrame({
        "Aliment": [
            class_names[i] for i in top_indices
        ],
        "Probabilité (%)": [
            float(predictions[i]) * 100 for i in top_indices
        ]
    })

    return predicted_class, confidence, top_results


# ============================================================
# 6. MENU LATÉRAL
# ============================================================

st.sidebar.title("🍽️ Navigation")

page = st.sidebar.radio(
    "Choisir une page",
    [
        "Accueil",
        "Reconnaissance d'un plat",
        "À propos du projet"
    ]
)

st.sidebar.divider()

st.sidebar.subheader("📦 Charger le modèle")

uploaded_model = st.sidebar.file_uploader(
    "Importer le modèle entraîné (.keras)",
    type=["keras"]
)

st.sidebar.caption(
    "Utilise le modèle EfficientNetV2B0 exporté depuis ton notebook."
)


# ============================================================
# 7. PAGE ACCUEIL
# ============================================================

if page == "Accueil":

    st.header("Bienvenue dans Deep Food ! 👋")

    st.write("""
    Deep Food est une application de classification d'images
    alimentaires basée sur le Deep Learning.

    Elle utilise **EfficientNetV2B0**, un réseau de neurones
    pré-entraîné, puis adapté à la classification des 101
    catégories du dataset Food-101.
    """)

    st.markdown("### Fonctionnalités")

    col1, col2, col3 = st.columns(3)

    col1.metric("Catégories", "101")
    col2.metric("Architecture", "EfficientNetV2B0")
    col3.metric("Type de tâche", "Classification")

    st.info(
        "Pour commencer, charge ton modèle .keras dans "
        "la barre latérale, puis ouvre la page "
        "'Reconnaissance d'un plat'."
    )


# ============================================================
# 8. PAGE RECONNAISSANCE D'UN PLAT
# ============================================================

elif page == "Reconnaissance d'un plat":

    st.header("🔍 Identifier un plat")

    if uploaded_model is None:

        st.warning(
            "Importe d'abord ton modèle entraîné (.keras) "
            "dans la barre latérale."
        )

    else:

        uploaded_image = st.file_uploader(
            "Importer une image alimentaire",
            type=["jpg", "jpeg", "png"]
        )

        if uploaded_image is not None:

            # Lecture de l'image
            image = Image.open(uploaded_image).convert("RGB")

            col1, col2 = st.columns(2)

            with col1:

                st.subheader("Image importée")
                st.image(
                    image,
                    use_container_width=True
                )

            with col2:

                st.subheader("Résultat de la prédiction")

                if st.button(
                    "🍽️ Identifier le plat",
                    type="primary"
                ):

                    try:

                        with st.spinner(
                            "Analyse de l'image en cours..."
                        ):

                            # Chargement du modèle
                            model = load_model(
                                uploaded_model.getvalue()
                            )

                            # Chargement des classes
                            class_names = get_class_names()

                            # Prédiction
                            (
                                predicted_class,
                                confidence,
                                top_results
                            ) = predict_food(
                                model,
                                image,
                                class_names
                            )

                        st.success(
                            f"Plat identifié : {predicted_class}"
                        )

                        st.metric(
                            "Niveau de confiance du modèle",
                            f"{confidence:.2f} %"
                        )

                        st.progress(
                            min(confidence / 100, 1.0)
                        )

                        st.subheader("Top 5 des prédictions")

                        st.dataframe(
                            top_results,
                            use_container_width=True,
                            hide_index=True
                        )

                        # Graphique des probabilités
                        fig, ax = plt.subplots(figsize=(8, 4))

                        ax.barh(
                            top_results["Aliment"][::-1],
                            top_results["Probabilité (%)"][::-1]
                        )

                        ax.set_xlabel("Probabilité (%)")
                        ax.set_title("Les 5 classes les plus probables")

                        st.pyplot(fig)
                        plt.close(fig)

                    except Exception as e:

                        st.error(
                            f"Erreur pendant la prédiction : {e}"
                        )


# ============================================================
# 9. PAGE À PROPOS
# ============================================================

elif page == "À propos du projet":

    st.header("📚 À propos de Deep Food")

    st.write("""
    Ce projet utilise le dataset **Food-101**, qui contient
    101 catégories d'aliments.

    Le modèle utilisé est EfficientNetV2B0.

    Le notebook réalise deux étapes :

    1. Extraction de caractéristiques avec les poids
       pré-entraînés du réseau.
    2. Fine-tuning du modèle pour améliorer sa capacité
       à reconnaître les catégories alimentaires.
    """)

    st.subheader("Exemples de catégories")

    examples = [
        "pizza",
        "hamburger",
        "sushi",
        "ice_cream",
        "french_fries",
        "sushi",
        "steak",
        "waffles"
    ]

    st.write(", ".join(examples))

    st.info(
        "Le modèle fournit une prédiction automatique. "
        "Il peut se tromper lorsque l'image est floue, "
        "mal cadrée ou contient plusieurs aliments."
    )