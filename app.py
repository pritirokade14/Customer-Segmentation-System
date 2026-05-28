
import streamlit as st
import pickle
import numpy as np
import pandas as pd
import plotly.express as px

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Customer Segmentation System",
    page_icon="📊",
    layout="wide"
)

# ---------------- LOAD MODEL ----------------
model = pickle.load(open("model.pkl", "rb"))

# ---------------- LOAD DATA ----------------
rfm = pd.read_csv("rfm_segments.csv")

# ---------------- SEGMENT LABELS ----------------
cluster_labels = {
    0: "Occasional Customers",
    1: "Lost Customers",
    2: "Champions",
    3: "Loyal Customers"
}

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>

.main {
    background-color: #f5f7fa;
}

.title {
    text-align: center;
    font-size: 50px;
    font-weight: bold;
    color: #1f2937;
}

.subtitle {
    text-align: center;
    color: gray;
    font-size: 20px;
    margin-bottom: 30px;
}

.stButton>button {
    width: 100%;
    background-color: #2563eb;
    color: white;
    font-size: 18px;
    border-radius: 10px;
    height: 3em;
    border: none;
}

.stButton>button:hover {
    background-color: #1d4ed8;
    color: white;
}

</style>
""", unsafe_allow_html=True)

# ---------------- SIDEBAR ----------------
st.sidebar.title("📌 Navigation")

page = st.sidebar.selectbox(
    "Go To",
    ["Home", "Dashboard", "About"]
)

st.sidebar.markdown("---")

st.sidebar.info(
    """
    Customer Segmentation System
    
    Built using:
    - Python
    - Streamlit
    - Machine Learning
    - KMeans Clustering
    - Plotly
    """
)

# =========================================================
# HOME PAGE
# =========================================================

if page == "Home":

    st.markdown(
        '<div class="title">📊 Customer Segmentation System</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Machine Learning based customer segmentation using RFM Analysis'
        '</div>',
        unsafe_allow_html=True
    )

    # ---------------- METRICS ----------------
    st.subheader("📈 Business Metrics")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Customers", len(rfm))

    col2.metric(
        "Champions",
        len(rfm[rfm['Segment'] == 'Champions'])
    )

    col3.metric(
        "Loyal Customers",
        len(rfm[rfm['Segment'] == 'Loyal'])
    )

    st.markdown("---")

    # ---------------- INPUT SECTION ----------------
    st.subheader("🧾 Enter Customer Details")

    col1, col2 = st.columns(2)

    with col1:
        recency = st.number_input(
            "Recency (Days since last purchase)",
            min_value=0.0,
            value=1.0
        )

    with col2:
        frequency = st.number_input(
            "Frequency (Number of purchases)",
            min_value=0.0,
            value=1.0
        )

    monetary = st.number_input(
        "Monetary Value (Total amount spent)",
        min_value=0.0,
        value=100.0
    )

    # ---------------- PREDICTION ----------------
    if st.button("Predict Customer Segment"):

        data = np.array([[recency, frequency, monetary]])

        prediction = model.predict(data)[0]

        segment = cluster_labels[prediction]

        st.markdown("---")

        if segment == "Champions":
            st.success(f"🏆 Predicted Segment: {segment}")
            st.info(
                "Business Insight: Offer premium rewards and loyalty programs."
            )

        elif segment == "Loyal Customers":
            st.info(f"⭐ Predicted Segment: {segment}")
            st.info(
                "Business Insight: Recommend memberships and exclusive offers."
            )

        elif segment == "Lost Customers":
            st.error(f"⚠️ Predicted Segment: {segment}")
            st.warning(
                "Business Insight: Send discount campaigns to re-engage."
            )

        else:
            st.warning(f"📌 Predicted Segment: {segment}")
            st.info(
                "Business Insight: Encourage repeat purchases with offers."
            )

# =========================================================
# DASHBOARD PAGE
# =========================================================

elif page == "Dashboard":

    st.title("📈 Analytics Dashboard")

    st.write("Customer segmentation insights and visualizations")

    # ---------------- PIE CHART ----------------
    st.subheader("Customer Segment Distribution")

    fig1 = px.pie(
        rfm,
        names='Segment',
        title='Customer Segments Distribution'
    )

    st.plotly_chart(fig1, use_container_width=True)

    # ---------------- SCATTER PLOT ----------------
    st.subheader("RFM Cluster Visualization")

    fig2 = px.scatter(
        rfm,
        x='Frequency',
        y='Monetary',
        color='Segment',
        hover_data=['Recency']
    )

    st.plotly_chart(fig2, use_container_width=True)

    # ---------------- DOWNLOAD BUTTON ----------------
    st.subheader("Download Segmentation Report")

    csv = rfm.to_csv(index=False)

    st.download_button(
        label="📥 Download CSV Report",
        data=csv,
        file_name='customer_segments.csv',
        mime='text/csv'
    )

# =========================================================
# ABOUT PAGE
# =========================================================

elif page == "About":

    st.title("ℹ️ About Project")

    st.write("""
    ## Customer Segmentation System
    
    This project uses Machine Learning and KMeans Clustering
    to segment customers based on RFM Analysis.
    
    ### Features
    - Customer Segmentation
    - RFM Analysis
    - Business Insights
    - Interactive Dashboard
    - Data Visualization
    - CSV Report Download
    
    ### Technologies Used
    - Python
    - Streamlit
    - Pandas
    - NumPy
    - Scikit-learn
    - Plotly
    
    ### Machine Learning Algorithm
    - KMeans Clustering
    
    ### Objective
    To help businesses understand customer behavior
    and improve marketing strategies.
    """)

# ---------------- FOOTER ----------------
st.markdown("---")

st.caption(
    "Developed by Priti Rokade | Machine Learning Project"
)

