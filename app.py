import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Estimation Prix Immobilier à Kenitra", layout="centered")

@st.cache_data
def load_data():
    df = pd.read_csv("KenitraAppartement_clean.csv")
    df.columns = df.columns.str.strip().str.replace(' ', '_')
    return df

df = load_data()


quartiers = [
    "x0_Assam", "x0_Bir_Rami_Est", "x0_Bir_Rami_Ouest", "x0_Centre",
    "x0_El_Hadadda", "x0_Ismalia", "x0_La_Ville_Haute", "x0_Maamora",
    "x0_Maghrib_Arabi", "x0_Mellah", "x0_Mimosas", "x0_Oulad_Wjih",
    "x0_Val_Fleuri"
]

numeric_cols = ['Surface_m2', 'Chambers', 'Salle_de_bain']
bool_cols = ['Garage','Securite', 'Jardin', 'Ascenseur', 'Climatisation', 'Cuisine_equipee', 'Meuble', 'Four']
all_features = numeric_cols + bool_cols + quartiers

columns_needed = ['Price'] + all_features
existing_cols = [col for col in columns_needed if col in df.columns]
df = df[existing_cols]

for col in numeric_cols:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')

for col in bool_cols:
    if col in df.columns:
        df[col] = df[col].map({'Oui': 1, 'Non': 0}).fillna(0).astype(int)
    else:
        df[col] = 0


for col in quartiers:
    if col not in df.columns:
        df[col] = 0


df.dropna(subset=['Price', 'Surface_m2'], inplace=True)

X = df[all_features]
y = df['Price']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

model = LinearRegression()
model.fit(X_scaled, y)


st.title("🏘️ Estimation du prix d’un appartement à Kénitra")
st.markdown("Veuillez renseigner les caractéristiques de l'appartement 👇")

quartier_labels = [q.replace("x0_", "").replace("_", " ") for q in quartiers]
selected_label = st.selectbox("Quartier :", quartier_labels)
selected_quartier = quartiers[quartier_labels.index(selected_label)]


input_vals = {
    'Surface_m2': st.number_input("Surface (m²)", 10.0, 1000.0, 80.0),
    'Chambers': st.number_input("Nombre de chambres", 0, 10, 2),
    'Salle_de_bain': st.number_input("Nombre de salles de bain", 0, 10, 1),
    'Garage': st.selectbox("Garage", [0, 1])
}


for col in bool_cols:
    label = col.replace("_", " ")
    choix = st.selectbox(label, ['Non', 'Oui'], index=0)
    input_vals[col] = 1 if choix == 'Oui' else 0

if st.button("Prédire le prix"):
    input_data = []


    for col in numeric_cols + bool_cols:
        input_data.append(input_vals[col])

  
    for q in quartiers:
        input_data.append(1 if q == selected_quartier else 0)

  
    input_np = np.array(input_data).reshape(1, -1)
    input_scaled = scaler.transform(input_np)


    prediction = model.predict(input_scaled)[0]
    st.success(f"Prix estimé : {prediction:,.0f} MAD")
