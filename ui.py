import streamlit as st
import requests
import re
import joblib

st.title("📰 Fake News Detector with Smart Keyword Highlighting")

# Load the trained model and vectorizer from the model folder
vectorizer = joblib.load("model/vectorizer.pkl")
model = joblib.load("model/model.pkl")

# Input text area
text = st.text_area("Paste a news headline or article here")

# Button to check
if st.button("Check"):
    if not text:
        st.warning("Please enter some text!")
    else:
        try:
            # Send the text to the Flask backend
            response = requests.post(
                "http://127.0.0.1:5000/predict",
                json={"text": text}
            )
            result = response.json()
            
            # Display prediction
            st.subheader("Result")
            st.write(result["result"])
            st.write("Confidence:", result["confidence"], "%")

            # -----------------------------
            # Smart keyword highlighting
            # -----------------------------
            vector = vectorizer.transform([text])
            feature_names = vectorizer.get_feature_names_out()
            coefs = model.coef_[0]

            highlighted = []
            for word in text.split():
                clean_w = re.sub(r'\W+', '', word).lower()
                if clean_w in feature_names:
                    idx = list(feature_names).index(clean_w)
                    weight = coefs[idx]
                    # Highlight words with high influence
                    if abs(weight) > 0.5:  # adjust threshold if needed
                        highlighted.append(f"**{word}**")
                    else:
                        highlighted.append(word)
                else:
                    highlighted.append(word)

            st.markdown(" ".join(highlighted))
            # -----------------------------
            # End of highlighting
            # -----------------------------

        except:
            st.error("Error connecting to backend. Make sure Flask server is running.")