import os
import pickle
import warnings

import numpy as np
from flask import Flask, jsonify, request

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(BASE_DIR, "linear.pkl"), "rb") as f:
    model = pickle.load(f)

FEATURES = [
    "Square_Footage", "Num_Bedrooms", "Num_Bathrooms", "Year_Built",
    "Lot_Size", "Garage_Size", "Neighborhood_Quality",
]

app = Flask(__name__)

HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>House Price Predictor</title>
<style>
  *{box-sizing:border-box;margin:0;padding:0}
  body{font-family:Segoe UI,Arial,sans-serif;min-height:100vh;display:flex;align-items:center;justify-content:center;
       padding:24px 14px;background:linear-gradient(135deg,#4338ca,#7c3aed 50%,#06b6d4);color:#1e293b}
  .card{width:100%;max-width:760px;background:#fff;border-radius:22px;box-shadow:0 25px 60px rgba(0,0,0,.3);overflow:hidden}
  .head{text-align:center;padding:30px 24px 22px;background:linear-gradient(135deg,#eef2ff,#ecfeff)}
  .head h1{font-size:28px}.head p{color:#64748b;font-size:14px;margin-top:6px}
  form{padding:28px 32px 6px}
  .grid{display:grid;grid-template-columns:1fr 1fr;gap:18px}
  .full{grid-column:1/-1}
  label{display:flex;justify-content:space-between;font-size:13px;font-weight:600;margin-bottom:6px}
  label small{color:#64748b;font-weight:400}
  input[type=number]{width:100%;padding:12px;font-size:15px;border:1.5px solid #e2e8f0;border-radius:10px}
  input:focus{outline:none;border-color:#6366f1;box-shadow:0 0 0 4px rgba(99,102,241,.15)}
  input[type=range]{width:100%}
  .btns{display:flex;gap:12px;padding:22px 0 26px}
  button{font-size:16px;font-weight:600;border:0;border-radius:10px;padding:14px 20px;cursor:pointer}
  .go{flex:1;color:#fff;background:linear-gradient(135deg,#6366f1,#06b6d4)}
  .reset{background:#f1f5f9;color:#64748b}
  .result{display:none;margin:0 32px 30px;padding:22px;text-align:center;border-radius:14px;
          background:#eef2ff;border:1.5px dashed #6366f1}
  .result .k{font-size:12px;letter-spacing:1px;text-transform:uppercase;color:#64748b}
  .result .v{font-size:40px;font-weight:800;color:#4338ca;margin-top:4px}
  .result.bad .v{font-size:16px;color:#b91c1c}
  footer{text-align:center;padding:14px;font-size:12px;color:#64748b;border-top:1px solid #e2e8f0}
  @media(max-width:560px){.grid{grid-template-columns:1fr}form{padding:22px 18px 4px}.result{margin:0 18px 24px}}
</style>
</head>
<body>
<div class="card">
  <div class="head"><h1>&#127969; House Price Predictor</h1>
    <p>Enter property details to get an instant price estimate.</p></div>
  <form id="f">
    <div class="grid">
      <div><label>Square Footage <small>sq ft</small></label><input type="number" name="Square_Footage" placeholder="e.g. 2000" required></div>
      <div><label>Year Built</label><input type="number" name="Year_Built" placeholder="e.g. 2005" required></div>
      <div><label>Bedrooms</label><input type="number" name="Num_Bedrooms" placeholder="e.g. 3" required></div>
      <div><label>Bathrooms</label><input type="number" name="Num_Bathrooms" placeholder="e.g. 2" required></div>
      <div><label>Lot Size <small>acres</small></label><input type="number" step="0.01" name="Lot_Size" placeholder="e.g. 1.5" required></div>
      <div><label>Garage Size <small>cars</small></label><input type="number" name="Garage_Size" placeholder="e.g. 2" required></div>
      <div class="full"><label>Neighborhood Quality <b id="q">5</b></label>
        <input type="range" name="Neighborhood_Quality" min="1" max="10" value="5" oninput="q.textContent=this.value"></div>
    </div>
    <div class="btns"><button type="reset" class="reset">Reset</button><button type="submit" class="go" id="b">Predict Price</button></div>
  </form>
  <div class="result" id="r"><div class="k" id="k">Estimated Price</div><div class="v" id="v"></div></div>
  <footer>Built with Flask &amp; scikit-learn &middot; Asmita Balaji Nagre</footer>
</div>
<script>
const f=document.getElementById('f'),r=document.getElementById('r'),b=document.getElementById('b');
f.addEventListener('submit',async e=>{
  e.preventDefault(); b.disabled=true; b.textContent='Predicting...';
  try{
    const res=await fetch('/predict',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify(Object.fromEntries(new FormData(f)))});
    const d=await res.json();
    r.style.display='block';
    if(res.ok){r.classList.remove('bad');k.textContent='Estimated Price';v.textContent=d.formatted;}
    else{r.classList.add('bad');k.textContent='Error';v.textContent=d.error;}
  }catch(err){r.style.display='block';r.classList.add('bad');k.textContent='Error';v.textContent='Server not reachable.';}
  b.disabled=false; b.textContent='Predict Price';
});
f.addEventListener('reset',()=>{r.style.display='none';setTimeout(()=>q.textContent=5,0)});
</script>
</body>
</html>"""


@app.route("/")
def home():
    return HTML


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or request.form
    try:
        row = [float(data[name]) for name in FEATURES]
    except (KeyError, ValueError, TypeError):
        return jsonify(error="Please fill all fields with valid numbers."), 400
    price = max(float(model.predict(np.array([row]))[0]), 0.0)
    return jsonify(price=price, formatted="${:,.0f}".format(price))


@app.route("/health")
def health():
    return jsonify(status="ok")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
