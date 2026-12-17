import streamlit as st
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.neural_network import MLPRegressor

DATA_PATH = "your_file_modified.csv"

st.set_page_config(page_title="Energy Dashboard", page_icon="⚡", layout="centered")


@st.cache_data
def load_data(path):
    return pd.read_csv(path)


@st.cache_resource
def train_models(df):
    # Cluster city-month records on consumption vs. generation.
    X_cluster = df[['Cons_Total_MWh', 'Gen_Total_MWh']].dropna()
    kmeans = KMeans(n_clusters=3, random_state=42)
    clusters = pd.Series(kmeans.fit_predict(X_cluster), index=X_cluster.index)

    # Regress consumption on the three generation sources.
    X = df[['Gen_Gas_MWh', 'Gen_Coal_MWh', 'Gen_Renew_MWh']].fillna(0)
    y = df['Cons_Total_MWh'].fillna(0)
    nn_model = MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42)
    nn_model.fit(X, y)

    return clusters, nn_model


df = load_data(DATA_PATH)
clusters, nn_model = train_models(df)
df = df.assign(Cluster=clusters)

st.title("⚡ Energy Dashboard")
st.markdown("### Interactive Dashboard for Energy Data and Predictions")

city = st.selectbox("Select a city:", df['City'].unique())
city_data = df[df['City'] == city]

st.subheader(f"📊 Data for {city}")
st.write(city_data)

cluster_num = city_data['Cluster'].values[0]
st.info(f"🔎 The city **{city}** belongs to Cluster: **{cluster_num}**")

st.subheader("⚡ Energy Generation Sources")
plt.figure(figsize=(6, 4))
plt.bar(['Gas', 'Coal', 'Renewable'],
        [city_data['Gen_Gas_MWh'].values[0],
         city_data['Gen_Coal_MWh'].values[0],
         city_data['Gen_Renew_MWh'].values[0]],
        color=['orange', 'gray', 'green'])
plt.title(f"Generation Sources in {city}")
plt.ylabel("MWh")
st.pyplot(plt)

st.subheader("🤖 Predict Consumption")
gas = st.number_input("Enter Gas Generation (MWh):", min_value=0.0, value=100.0)
coal = st.number_input("Enter Coal Generation (MWh):", min_value=0.0, value=50.0)
renew = st.number_input("Enter Renewable Generation (MWh):", min_value=0.0, value=30.0)

if st.button("Predict Consumption"):
    pred = nn_model.predict([[gas, coal, renew]])[0]
    st.success(f"🔮 Predicted Consumption: **{pred:.2f} MWh**")

    total_gen = gas + coal + renew
    if pred > total_gen:
        st.error(f"⚠️ Predicted consumption ({pred:.2f} MWh) is higher than generation ({total_gen:.2f} MWh) → Deficit")
    else:
        st.success(f"✅ Generation ({total_gen:.2f} MWh) covers predicted consumption ({pred:.2f} MWh) → No Deficit")
