from flask import Flask, request, jsonify
import joblib

app = Flask(__name__)

# Load the trained model and vectorizer
model = joblib.load("model/model.pkl")
vectorizer = joblib.load("model/vectorizer.pkl")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    text = data.get("text", "")

    if not text:
        return jsonify({"error": "No text provided"}), 400

    # Convert text to vector
    vector = vectorizer.transform([text])

    # Get prediction and confidence
    prediction = model.predict(vector)[0]
    prob = model.predict_proba(vector)[0]
    confidence = round(max(prob) * 100, 2)

    # Determine result
    if confidence < 60:
        result = "Unknown"
    elif prediction == 1:
        result = "Likely Fake"
    else:
        result = "Likely Real"

    return jsonify({
        "result": result,
        "confidence": confidence
    })

if __name__ == "__main__":
    app.run(debug=True)