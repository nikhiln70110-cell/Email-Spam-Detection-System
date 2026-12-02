
from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

# Load trained model
with open("spam_model.pkl", "rb") as file:
    model = pickle.load(file)


@app.route("/", methods=["GET", "POST"])
def home():

    result = ""
    confidence = None
    error = ""
    message = ""

    if request.method == "POST":

        message = request.form.get("message", "").strip()

        if not message:
            error = "Please enter a message first."

        else:
            try:
                prediction = model.predict([message])
                predicted_label = int(prediction[0])

                probabilities = model.predict_proba([message])[0]
                class_index = list(model.classes_).index(predicted_label)

                confidence = round(
                    float(probabilities[class_index]) * 100, 2
                )

                if predicted_label == 1:
                    result = "Spam Message"
                else:
                    result = "Not Spam Message"

            except Exception:
                error = "Prediction failed. Please try again."

    return render_template(
        "index.html",
        result=result,
        confidence=confidence,
        error=error,
        message=message
    )


if __name__ == "__main__":
    app.run(debug=True)
