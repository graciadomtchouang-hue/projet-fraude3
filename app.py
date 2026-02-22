import streamlit as st
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# Entraînement du modèle au démarrage
@st.cache_resource
def train_model():
    df = pd.read_csv('creditcard.csv')
    X = df.drop('Class', axis=1)
    y = df['Class']

    scaler = StandardScaler()
    X['Amount'] = scaler.fit_transform(X[['Amount']])
    X['Time'] = scaler.fit_transform(X[['Time']])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    fraud_idx = np.where(y_train == 1)[0]
    legit_idx = np.where(y_train == 0)[0]
    np.random.seed(42)
    oversampled = np.random.choice(fraud_idx, size=len(legit_idx), replace=True)
    idx = np.concatenate([legit_idx, oversampled])
    np.random.shuffle(idx)

    X_bal = X_train.iloc[idx]
    y_bal = y_train.iloc[idx]

    rf = RandomForestClassifier(n_estimators=50, random_state=42,
                                 class_weight='balanced', n_jobs=-1)
    rf.fit(X_bal, y_bal)
    return rf, scaler

# Interface
st.title("🔍 Détection de Fraude à la Carte de Crédit")
st.markdown("Analysez vos transactions bancaires grâce au Machine Learning.")
st.markdown("---")

with st.spinner("⏳ Chargement du modèle... (1-2 minutes)"):
    model, scaler = train_model()

st.success("✅ Modèle prêt !")
st.markdown("---")

# Choix du mode
mode = st.radio("Choisissez le mode d'analyse :", 
                ["📁 Téléverser un fichier CSV", "✍️ Saisie manuelle"])

# ============================================================
# MODE 1 : Téléversement CSV
# ============================================================
if mode == "📁 Téléverser un fichier CSV":
    st.subheader("📁 Téléversement d'un fichier CSV")
    st.markdown("Le fichier doit contenir les colonnes : **Time, V1 à V28, Amount**")

    uploaded_file = st.file_uploader("Choisissez un fichier CSV", type=['csv'])

    if uploaded_file is not None:
        df_upload = pd.read_csv(uploaded_file)
        st.write("**Aperçu du fichier uploadé :**")
        st.dataframe(df_upload.head())

        # Vérification des colonnes
        required_cols = ['Time', 'Amount'] + [f'V{i}' for i in range(1, 29)]
        missing = [c for c in required_cols if c not in df_upload.columns]

        if missing:
            st.error(f"❌ Colonnes manquantes : {missing}")
        else:
            if st.button("🔎 Analyser toutes les transactions"):
                X_upload = df_upload[required_cols].copy()
                X_upload['Amount'] = scaler.transform(X_upload[['Amount']])
                X_upload['Time'] = (X_upload['Time'] - 94813.0) / 47488.0

                predictions = model.predict(X_upload)
                probas = model.predict_proba(X_upload)[:, 1]

                df_upload['Prédiction'] = ['⚠️ Fraude' if p == 1 else '✅ Légitime' for p in predictions]
                df_upload['Probabilité Fraude (%)'] = (probas * 100).round(2)

                # Résumé
                nb_fraudes = sum(predictions)
                nb_total = len(predictions)
                st.markdown("---")
                st.subheader("📊 Résultats")
                col1, col2, col3 = st.columns(3)
                col1.metric("Total transactions", nb_total)
                col2.metric("Fraudes détectées", nb_fraudes)
                col3.metric("Légitimes", nb_total - nb_fraudes)

                st.dataframe(df_upload[['Time', 'Amount', 'Prédiction', 'Probabilité Fraude (%)']].head(50))

                # Téléchargement des résultats
                csv_result = df_upload.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="⬇️ Télécharger les résultats",
                    data=csv_result,
                    file_name='resultats_fraude.csv',
                    mime='text/csv'
                )

# ============================================================
# MODE 2 : Saisie manuelle
# ============================================================
else:
    st.subheader("✍️ Saisie manuelle")
    st.sidebar.header("📋 Paramètres de la transaction")

    amount = st.sidebar.number_input("Montant (€)", min_value=0.0, value=100.0, step=1.0)
    time = st.sidebar.number_input("Temps (secondes)", min_value=0.0, value=50000.0)

    v_values = []
    for i in range(1, 29):
        v = st.sidebar.slider(f"V{i}", min_value=-10.0, max_value=10.0, value=0.0, step=0.1)
        v_values.append(v)

    amount_scaled = scaler.transform([[amount]])[0][0]
    time_scaled = (time - 94813.0) / 47488.0
    features = np.array([[time_scaled] + v_values + [amount_scaled]])

    if st.button("🔎 Analyser la transaction"):
        prediction = model.predict(features)[0]
        proba = model.predict_proba(features)[0]

        st.markdown("---")
        st.subheader("📊 Résultat")
        col1, col2 = st.columns(2)
        col1.metric("Probabilité Légitime", f"{proba[0]*100:.2f}%")
        col2.metric("Probabilité Fraude", f"{proba[1]*100:.2f}%")

        if prediction == 1:
            st.error("⚠️ TRANSACTION FRAUDULEUSE DÉTECTÉE !")
        else:
            st.success("✅ Transaction légitime")

st.markdown("---")
st.markdown("*Modèle : Random Forest | Dataset : Credit Card Fraud Detection (Kaggle)*")