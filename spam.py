from flask import Flask, render_template, request
import importlib.util

spec = importlib.util.spec_from_file_location("spam_real", "spam-real.py")
spam_real = importlib.util.module_from_spec(spec)
spec.loader.exec_module(spam_real)

check_sms = spam_real.check_sms


app = Flask(__name__)

@app.route("/", methods=["GET", "POST"])
def home():
    result = ""
    confidence = ""

    if request.method == "POST":
        sms = request.form["sms"]
        result, confidence = check_sms(sms)

    return render_template("index.html", result=result, confidence=confidence)

app.run(debug=True)
