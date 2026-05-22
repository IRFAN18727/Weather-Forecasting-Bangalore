import streamlit as st
import pandas as pd

st.title('Bangalore Historical Weather Data')

# Load the historical data
data_path = 'Data/BangloreDATA.csv'
try:
    df = pd.read_csv(data_path)
    st.write("Historical Data:")
    st.dataframe(df)
except FileNotFoundError:
    st.error(f"Error: The file {data_path} was not found. Please ensure it exists in the correct directory.")
except Exception as e:
    st.error(f"An error occurred while loading the data: {e}")
