import streamlit as st
import numpy as np
import pandas as pd
import joblib
import plotly.graph_objects as go
import matplotlib.pyplot as plt

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="AI Traffic Congestion Predictor",
    page_icon="🚦",
    layout="wide"
)

# ---------------- CUSTOM LIGHT CSS ----------------
st.markdown("""
<style>
            

.stApp{
    background-color:#f4f6fb;
}

h1,h2,h3{
    color:#2c3e50;
}

.metric-card{
    background-color:white;
    padding:20px;
    border-radius:10px;
    box-shadow:0px 4px 8px rgba(0,0,0,0.05);
    text-align:center;
}

section[data-testid="stSidebar"]{
    background-color:#ffffff;
}

.stButton>button{
    background-color:#2e86de;
    color:white;
    border-radius:8px;
    height:40px;
    width:200px;
}

</style>
""", unsafe_allow_html=True)

# ---------------- LOAD MODEL ----------------
model = joblib.load("traffic_model.pkl")

# ---------------- SIDEBAR ----------------
st.sidebar.title("🚦 Traffic Input Panel")

hour = st.sidebar.slider("Hour of Day", 0, 23, 8)

day = st.sidebar.selectbox(
    "Day of Week",
    ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
)

vehicle_count = st.sidebar.number_input(
    "Vehicle Count",
    min_value=0,
    value=100
)

weather = st.sidebar.selectbox(
    "Weather Condition",
    ["Clear","Rain","Clouds"]
)

# convert categorical values
day_dict={
"Monday":0,"Tuesday":1,"Wednesday":2,
"Thursday":3,"Friday":4,"Saturday":5,"Sunday":6
}

weather_dict={
"Clear":0,"Rain":1,"Clouds":2
}

day_num=day_dict[day]
weather_num=weather_dict[weather]

# ---------------- MAIN TITLE ----------------
st.title("🚗 AI-Based Traffic Congestion Prediction")
st.write("Predict traffic congestion using machine learning.")

# ---------------- PREDICTION ----------------
if st.button("Predict Traffic"):

    input_data = pd.DataFrame({
        "hour":[hour],
        "day":[day_num],
        "vehicle_count":[vehicle_count],
        "weather":[weather_num]
    })

    prediction = model.predict(input_data)[0]

    st.subheader("📊 Prediction Result")

    col1,col2,col3=st.columns(3)

    with col1:
        st.metric("Vehicle Count",vehicle_count)

    with col2:
        st.metric("Hour",hour)

    with col3:
        st.metric("Predicted Traffic",round(prediction,2))

    # traffic level
    if prediction<1500:
        st.success("🟢 Low Traffic")
        traffic_level="Low"

    elif prediction<3000:
        st.warning("🟡 Medium Traffic")
        traffic_level="Medium"

    else:
        st.error("🔴 High Traffic")
        traffic_level="High"

# ---------------- TRAFFIC METER ----------------
    st.subheader("🚦 Traffic Meter")

    fig=go.Figure(go.Indicator(
        mode="gauge+number",
        value=prediction,
        title={'text':"Traffic Level"},
        gauge={
            'axis':{'range':[0,5000]},
            'steps':[
                {'range':[0,1500],'color':"green"},
                {'range':[1500,3000],'color':"yellow"},
                {'range':[3000,5000],'color':"red"}
            ]
        }
    ))

    st.plotly_chart(fig, width="stretch")

# ---------------- TRAFFIC TREND GRAPH ----------------
    st.subheader("📈 Traffic Trend Over 24 Hours")

    hours=list(range(24))
    traffic_trend=[]

    for h in hours:

        trend_data = pd.DataFrame({
            "hour":[h],
            "day":[day_num],
            "vehicle_count":[vehicle_count],
            "weather":[weather_num]
        })

        pred=model.predict(trend_data)[0]
        traffic_trend.append(pred)

    fig2,ax=plt.subplots()

    ax.plot(hours,traffic_trend,marker="o")

    ax.set_xlabel("Hour")
    ax.set_ylabel("Traffic Level")
    ax.set_title("Predicted Traffic Trend")

    st.pyplot(fig2)