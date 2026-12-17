"""
House Price Predictor - Flask + scikit-learn
Author : Asmita Balaji Nagre

Files needed in the same folder:  app.py, requirements.txt, linear.pkl
Run locally : python app.py
Render start: gunicorn app:app
"""
import json
import os
import pickle
import warnings
from datetime import datetime

import numpy as np
from flask import Flask, jsonify, request

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------
# Load model
# ----------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(BASE_DIR, "linear.pkl"), "rb") as f:
    model = pickle.load(f)

# name, label, min, max, integer?
FEATURES = [
    ("Square_Footage", "Square Footage", 300, 10000, True),
    ("Num_Bedrooms", "Bedrooms", 1, 10, True),
    ("Num_Bathrooms", "Bathrooms", 1, 10, True),
    ("Year_Built", "Year Built", 1800, datetime.now().year, True),
    ("Lot_Size", "Lot Size", 0, 50, False),
    ("Garage_Size", "Garage Size", 0, 6, True),
    ("Neighborhood_Quality", "Neighborhood Quality", 1, 10, True),
]
NAMES = [f[0] for f in FEATURES]

app = Flask(__name__)

# ----------------------------------------------------------------------------
# Front-end (single page, no template files needed)
# ----------------------------------------------------------------------------
HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="description" content="Machine learning web app that predicts house prices using Linear Regression.">
<title>House Price Predictor | AI Powered Estimates</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700;800&display=swap" rel="stylesheet">
<style>
  :root{
    --c1:#6366f1; --c2:#8b5cf6; --c3:#06b6d4; --c4:#ec4899;
    --ink:#0f172a; --muted:#64748b; --line:rgba(148,163,184,.35);
    --glass:rgba(255,255,255,.88);
  }
  *{box-sizing:border-box;margin:0;padding:0}
  html{scroll-behavior:smooth}
  body{
    font-family:'Poppins',system-ui,sans-serif; color:var(--ink); min-height:100vh; overflow-x:hidden;
    background:linear-gradient(-45deg,#1e1b4b,#4338ca,#7c3aed,#0e7490,#1e1b4b);
    background-size:400% 400%; animation:bgShift 18s ease infinite;
  }
  @keyframes bgShift{0%{background-position:0% 50%}50%{background-position:100% 50%}100%{background-position:0% 50%}}

  /* ---------- floating background shapes ---------- */
  .blobs{position:fixed;inset:0;z-index:0;overflow:hidden;pointer-events:none}
  .blob{position:absolute;border-radius:50%;filter:blur(60px);opacity:.45;animation:float 14s ease-in-out infinite}
  .b1{width:380px;height:380px;background:#6366f1;top:-100px;left:-80px}
  .b2{width:320px;height:320px;background:#06b6d4;bottom:-90px;right:-60px;animation-delay:-4s}
  .b3{width:260px;height:260px;background:#ec4899;top:40%;left:55%;animation-delay:-8s;opacity:.28}
  @keyframes float{0%,100%{transform:translate(0,0) scale(1)}33%{transform:translate(40px,-50px) scale(1.12)}66%{transform:translate(-30px,40px) scale(.92)}}
  .house-float{position:absolute;font-size:34px;opacity:.18;animation:rise 16s linear infinite}
  @keyframes rise{from{transform:translateY(110vh) rotate(0)}to{transform:translateY(-20vh) rotate(360deg)}}

  .wrap{position:relative;z-index:1;max-width:1120px;margin:0 auto;padding:46px 20px 30px}

  /* ---------- hero ---------- */
  .hero{text-align:center;color:#fff;animation:fadeDown .9s ease both}
  .pill{display:inline-flex;align-items:center;gap:8px;padding:7px 16px;border-radius:999px;font-size:12px;font-weight:600;letter-spacing:.8px;
        background:rgba(255,255,255,.14);border:1px solid rgba(255,255,255,.28);backdrop-filter:blur(8px)}
  .dot{width:8px;height:8px;border-radius:50%;background:#34d399;animation:pulse 1.8s infinite}
  @keyframes pulse{0%{box-shadow:0 0 0 0 rgba(52,211,153,.7)}100%{box-shadow:0 0 0 12px rgba(52,211,153,0)}}
  .hero h1{font-size:clamp(32px,6vw,58px);font-weight:800;letter-spacing:-1.5px;margin:18px 0 12px;line-height:1.1}
  .grad{background:linear-gradient(90deg,#a5b4fc,#67e8f9,#f9a8d4,#a5b4fc);background-size:300% 100%;-webkit-background-clip:text;background-clip:text;color:transparent;animation:shine 6s linear infinite}
  @keyframes shine{to{background-position:300% 0}}
  .hero p{max-width:640px;margin:0 auto;color:#c7d2fe;font-size:17px;font-weight:300}
  .stack{display:flex;flex-wrap:wrap;justify-content:center;gap:10px;margin-top:24px}
  .stack span{font-size:13px;font-weight:500;padding:7px 15px;border-radius:10px;background:rgba(255,255,255,.12);border:1px solid rgba(255,255,255,.18);
              transition:.25s;cursor:default}
  .stack span:hover{transform:translateY(-4px);background:rgba(255,255,255,.22)}
  @keyframes fadeDown{from{opacity:0;transform:translateY(-30px)}to{opacity:1;transform:none}}
  @keyframes fadeUp{from{opacity:0;transform:translateY(34px)}to{opacity:1;transform:none}}

  /* ---------- stats strip ---------- */
  .stats{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;max-width:720px;margin:34px auto 0}
  .stat{text-align:center;padding:16px 10px;border-radius:16px;color:#fff;background:rgba(255,255,255,.1);border:1px solid rgba(255,255,255,.18);
        backdrop-filter:blur(10px);animation:fadeUp .8s ease both}
  .stat:nth-child(2){animation-delay:.12s}.stat:nth-child(3){animation-delay:.24s}
  .stat b{display:block;font-size:26px;font-weight:700}
  .stat small{font-size:12px;color:#c7d2fe}

  /* ---------- layout ---------- */
  main{display:grid;grid-template-columns:1.45fr 1fr;gap:26px;margin-top:38px}
  .card{background:var(--glass);backdrop-filter:blur(18px);border-radius:26px;padding:34px;border:1px solid rgba(255,255,255,.6);
        box-shadow:0 30px 70px rgba(2,6,23,.35);animation:fadeUp .9s ease both}
  .card.right{animation-delay:.15s}
  .card h2{font-size:21px;font-weight:700;display:flex;align-items:center;gap:10px}
  .card .sub{color:var(--muted);font-size:14px;margin:4px 0 24px}

  /* ---------- form ---------- */
  .grid{display:grid;grid-template-columns:1fr 1fr;gap:20px}
  .field{opacity:0;animation:fadeUp .6s ease forwards}
  .field.full{grid-column:1/-1}
  label{display:flex;justify-content:space-between;align-items:center;font-size:13px;font-weight:600;margin-bottom:8px}
  label small{font-weight:400;color:var(--muted)}
  .inp{display:flex;align-items:center;border:1.8px solid var(--line);border-radius:14px;background:#fff;transition:.25s;overflow:hidden}
  .inp:focus-within{border-color:var(--c1);box-shadow:0 0 0 5px rgba(99,102,241,.15);transform:translateY(-2px)}
  .inp .ic{padding:0 4px 0 14px;font-size:18px}
  .inp input{flex:1;min-width:0;border:0;outline:0;padding:14px 10px;font:inherit;font-size:15px;background:transparent}
  .inp button.st{border:0;background:#f1f5f9;width:38px;align-self:stretch;font-size:18px;font-weight:600;color:var(--c1);cursor:pointer;transition:.2s}
  .inp button.st:hover{background:var(--c1);color:#fff}
  .inp.bad{border-color:#ef4444;animation:shake .4s}
  @keyframes shake{25%{transform:translateX(-6px)}50%{transform:translateX(6px)}75%{transform:translateX(-4px)}}
  .err{font-size:12px;color:#dc2626;margin-top:5px;min-height:0}

  /* slider */
  .qwrap{padding:16px 18px;border:1.8px solid var(--line);border-radius:14px;background:#fff}
  input[type=range]{-webkit-appearance:none;appearance:none;width:100%;height:8px;border-radius:99px;outline:none;
        background:linear-gradient(90deg,var(--c1) var(--p,44%),#e2e8f0 var(--p,44%))}
  input[type=range]::-webkit-slider-thumb{-webkit-appearance:none;width:24px;height:24px;border-radius:50%;background:#fff;border:5px solid var(--c1);cursor:pointer;box-shadow:0 4px 12px rgba(99,102,241,.5);transition:.2s}
  input[type=range]::-webkit-slider-thumb:hover{transform:scale(1.2)}
  input[type=range]::-moz-range-thumb{width:16px;height:16px;border-radius:50%;background:#fff;border:5px solid var(--c1);cursor:pointer}
  .stars{font-size:20px;letter-spacing:2px;margin-top:10px;color:#f59e0b;transition:.2s}
  .qv{font-weight:800;color:var(--c1);font-size:18px}

  /* buttons */
  .actions{display:flex;gap:12px;margin-top:28px}
  button{font:inherit}
  .btn{position:relative;overflow:hidden;border:0;border-radius:14px;padding:16px 24px;font-size:16px;font-weight:600;cursor:pointer;transition:.25s}
  .primary{flex:1;color:#fff;background:linear-gradient(135deg,var(--c1),var(--c2) 50%,var(--c3));background-size:200% 100%;
           box-shadow:0 12px 28px rgba(99,102,241,.45)}
  .primary:hover{transform:translateY(-3px);background-position:100% 0;box-shadow:0 18px 34px rgba(99,102,241,.55)}
  .primary:disabled{opacity:.75;cursor:wait;transform:none}
  .ghost{background:#f1f5f9;color:var(--muted)}
  .ghost:hover{background:#e2e8f0}
  .ripple{position:absolute;border-radius:50%;background:rgba(255,255,255,.55);transform:scale(0);animation:rip .6s linear;pointer-events:none}
  @keyframes rip{to{transform:scale(4);opacity:0}}
  .spin{display:inline-block;width:16px;height:16px;border:3px solid rgba(255,255,255,.4);border-top-color:#fff;border-radius:50%;animation:rot .7s linear infinite;vertical-align:-3px;margin-right:8px}
  @keyframes rot{to{transform:rotate(360deg)}}

  /* ---------- result ---------- */
  .result{display:none;margin-top:28px;padding:28px;border-radius:20px;text-align:center;position:relative;overflow:hidden;
          background:linear-gradient(135deg,#eef2ff,#ecfeff,#fdf2f8);border:1.8px dashed var(--c1)}
  .result.show{display:block;animation:pop .6s cubic-bezier(.2,1.4,.4,1)}
  @keyframes pop{from{opacity:0;transform:scale(.85)}to{opacity:1;transform:none}}
  .result .k{font-size:12px;letter-spacing:1.5px;text-transform:uppercase;color:var(--muted);font-weight:600}
  .result .v{font-size:clamp(36px,6vw,54px);font-weight:800;letter-spacing:-1.5px;margin:4px 0;
             background:linear-gradient(135deg,#4338ca,var(--c3),var(--c4));-webkit-background-clip:text;background-clip:text;color:transparent}
  .result .meta{display:flex;justify-content:center;flex-wrap:wrap;gap:10px;margin-top:10px}
  .chip{font-size:12px;font-weight:600;padding:6px 13px;border-radius:999px;background:#fff;border:1px solid var(--line);color:#334155}
  .result.badbox{background:#fef2f2;border-color:#ef4444}
  .result.badbox .v{font-size:17px;background:none;-webkit-text-fill-color:#b91c1c;color:#b91c1c}
  #confetti{position:fixed;inset:0;pointer-events:none;z-index:50}

  /* ---------- breakdown ---------- */
  .brk{display:none;margin-top:22px}
  .brk.show{display:block;animation:fadeUp .6s ease both}
  .brk h3{font-size:14px;font-weight:700;margin-bottom:12px}
  .row{display:grid;grid-template-columns:120px 1fr 88px;gap:10px;align-items:center;font-size:12.5px;margin-bottom:9px}
  .track{height:10px;border-radius:99px;background:#e2e8f0;overflow:hidden}
  .bar{height:100%;width:0;border-radius:99px;transition:width 1.1s cubic-bezier(.2,.8,.2,1)}
  .bar.p{background:linear-gradient(90deg,var(--c1),var(--c3))}
  .bar.n{background:linear-gradient(90deg,#f97316,#ef4444)}
  .row b{text-align:right;font-weight:600}

  /* ---------- right column ---------- */
  .impact{list-style:none}
  .impact li{display:flex;justify-content:space-between;gap:10px;padding:13px 0;border-bottom:1px solid var(--line);font-size:14px;transition:.2s}
  .impact li:hover{padding-left:8px;background:rgba(99,102,241,.05)}
  .impact li:last-child{border:0}
  .impact small{color:var(--muted)}
  .pos{color:#059669}.neg{color:#dc2626}
  .note{margin-top:14px;font-size:12px;color:var(--muted)}
  .hist-title{margin:30px 0 12px;font-size:16px;font-weight:700}
  .hist{list-style:none}
  .hist li{display:flex;justify-content:space-between;align-items:center;padding:12px 14px;margin-bottom:9px;border-radius:12px;background:#fff;border:1px solid var(--line);
           font-size:13px;animation:slideIn .45s ease both}
  .hist li b{color:var(--c1)}
  .empty{font-size:13px;color:var(--muted);text-align:center;padding:14px;border:1.5px dashed var(--line);border-radius:12px}
  @keyframes slideIn{from{opacity:0;transform:translateX(30px)}to{opacity:1;transform:none}}

  footer{position:relative;z-index:1;text-align:center;color:#c7d2fe;font-size:13px;padding:22px 20px 34px}
  footer strong{color:#fff}

  @media(max-width:900px){main{grid-template-columns:1fr}}
  @media(max-width:560px){.grid{grid-template-columns:1fr}.card{padding:24px 18px}.actions{flex-direction:column-reverse}.stats{grid-template-columns:1fr}.row{grid-template-columns:96px 1fr 74px}}
  @media(prefers-reduced-motion:reduce){*{animation-duration:.01ms!important;animation-iteration-count:1!important;transition-duration:.01ms!important}}
</style>
</head>
<body>
<div class="blobs">
  <div class="blob b1"></div><div class="blob b2"></div><div class="blob b3"></div>
  <span class="house-float" style="left:8%;animation-duration:19s">&#127968;</span>
  <span class="house-float" style="left:30%;animation-duration:24s;animation-delay:-6s">&#127969;</span>
  <span class="house-float" style="left:62%;animation-duration:21s;animation-delay:-11s">&#127969;</span>
  <span class="house-float" style="left:86%;animation-duration:26s;animation-delay:-3s">&#127968;</span>
</div>
<canvas id="confetti"></canvas>

<div class="wrap">
  <section class="hero">
    <span class="pill"><span class="dot"></span> MACHINE LEARNING &middot; LIVE MODEL</span>
    <h1>Predict Your <span class="grad">Dream Home</span> Price</h1>
    <p>Enter the property details and a trained Linear Regression model estimates its market price in an instant.</p>
    <div class="stack"><span>Python</span><span>Flask</span><span>scikit-learn</span><span>NumPy</span><span>REST API</span><span>Render</span></div>
    <div class="stats">
      <div class="stat"><b data-count="7">0</b><small>Input features</small></div>
      <div class="stat"><b>&lt; 1s</b><small>Prediction time</small></div>
      <div class="stat"><b>Linear</b><small>Regression model</small></div>
    </div>
  </section>

  <main>
    <!-- ================= FORM ================= -->
    <section class="card">
      <h2>&#128269; Property Details</h2>
      <p class="sub">Fill in every field, then press <b>Predict Price</b>.</p>

      <form id="form" novalidate>
        <div class="grid">
          <div class="field" style="animation-delay:.1s">
            <label>Square Footage <small>sq ft</small></label>
            <div class="inp"><span class="ic">&#128207;</span><input type="number" name="Square_Footage" min="300" max="10000" step="50" placeholder="e.g. 2000"></div>
            <div class="err" data-e="Square_Footage"></div>
          </div>
          <div class="field" style="animation-delay:.18s">
            <label>Year Built</label>
            <div class="inp"><span class="ic">&#128197;</span><input type="number" name="Year_Built" min="1800" max="2100" step="1" placeholder="e.g. 2005"></div>
            <div class="err" data-e="Year_Built"></div>
          </div>
          <div class="field" style="animation-delay:.26s">
            <label>Bedrooms</label>
            <div class="inp"><span class="ic">&#128719;</span><input type="number" name="Num_Bedrooms" min="1" max="10" step="1" placeholder="e.g. 3">
              <button type="button" class="st" data-step="-1">&minus;</button><button type="button" class="st" data-step="1">+</button></div>
            <div class="err" data-e="Num_Bedrooms"></div>
          </div>
          <div class="field" style="animation-delay:.34s">
            <label>Bathrooms</label>
            <div class="inp"><span class="ic">&#128704;</span><input type="number" name="Num_Bathrooms" min="1" max="10" step="1" placeholder="e.g. 2">
              <button type="button" class="st" data-step="-1">&minus;</button><button type="button" class="st" data-step="1">+</button></div>
            <div class="err" data-e="Num_Bathrooms"></div>
          </div>
          <div class="field" style="animation-delay:.42s">
            <label>Lot Size <small>acres</small></label>
            <div class="inp"><span class="ic">&#127795;</span><input type="number" name="Lot_Size" min="0" max="50" step="0.1" placeholder="e.g. 1.5"></div>
            <div class="err" data-e="Lot_Size"></div>
          </div>
          <div class="field" style="animation-delay:.5s">
            <label>Garage Size <small>cars</small></label>
            <div class="inp"><span class="ic">&#128663;</span><input type="number" name="Garage_Size" min="0" max="6" step="1" placeholder="e.g. 2">
              <button type="button" class="st" data-step="-1">&minus;</button><button type="button" class="st" data-step="1">+</button></div>
            <div class="err" data-e="Garage_Size"></div>
          </div>
          <div class="field full" style="animation-delay:.58s">
            <label>Neighborhood Quality <span class="qv" id="qv">5 / 10</span></label>
            <div class="qwrap">
              <input type="range" name="Neighborhood_Quality" id="nq" min="1" max="10" step="1" value="5">
              <div class="stars" id="stars"></div>
            </div>
          </div>
        </div>

        <div class="actions">
          <button type="reset" class="btn ghost">&#8635; Reset</button>
          <button type="submit" class="btn primary" id="go">&#10024; Predict Price</button>
        </div>
      </form>

      <div class="result" id="result">
        <div class="k" id="rk">Estimated Market Price</div>
        <div class="v" id="rv">$0</div>
        <div class="meta" id="rmeta"></div>
      </div>

      <div class="brk" id="brk">
        <h3>&#128200; What drove this price?</h3>
        <div id="brkRows"></div>
        <p class="note" id="base"></p>
      </div>
    </section>

    <!-- ================= SIDE ================= -->
    <aside class="card right">
      <h2>&#129504; How the model thinks</h2>
      <p class="sub">Learned effect of each feature on price, with all others held constant.</p>
      <ul class="impact" id="impact"></ul>
      <p class="note">Values come straight from the model's coefficients. Estimates are for demonstration only.</p>

      <div class="hist-title">&#128339; Recent predictions</div>
      <ul class="hist" id="hist"></ul>
      <div class="empty" id="empty">No predictions yet &mdash; try one!</div>
    </aside>
  </main>
</div>

<footer>Built with &hearts; by <strong>Asmita Balaji Nagre</strong> &middot; Flask &amp; scikit-learn</footer>

<script>
const IMPACT = __IMPACT__;
const $ = s => document.querySelector(s);
const form = $('#form'), go = $('#go'), result = $('#result');
const money = n => '$' + Math.round(n).toLocaleString('en-US');

/* ---------- impact list ---------- */
$('#impact').innerHTML = IMPACT.map(i =>
  `<li><span>${i.label} <small>${i.unit ? '(per ' + i.unit + ')' : ''}</small></span>
   <b class="${i.effect >= 0 ? 'pos' : 'neg'}">${i.effect >= 0 ? '+' : '\u2212'}${money(Math.abs(i.effect))}</b></li>`).join('');

/* ---------- animated counters ---------- */
function countUp(el, to, ms = 1300, fmt = money) {
  const t0 = performance.now();
  (function tick(t) {
    const p = Math.min((t - t0) / ms, 1), e = 1 - Math.pow(1 - p, 4);
    el.textContent = fmt(to * e);
    if (p < 1) requestAnimationFrame(tick);
  })(t0);
}
document.querySelectorAll('[data-count]').forEach(el => countUp(el, +el.dataset.count, 1400, n => Math.round(n)));

/* ---------- slider + stars ---------- */
const nq = $('#nq');
function paintQ() {
  const v = +nq.value;
  $('#qv').textContent = v + ' / 10';
  nq.style.setProperty('--p', ((v - 1) / 9 * 100) + '%');
  $('#stars').textContent = '\u2605'.repeat(Math.ceil(v / 2)) + '\u2606'.repeat(5 - Math.ceil(v / 2));
}
nq.addEventListener('input', paintQ); paintQ();

/* ---------- steppers ---------- */
document.querySelectorAll('.st').forEach(b => b.addEventListener('click', () => {
  const inp = b.parentElement.querySelector('input');
  const min = +inp.min, max = +inp.max;
  let v = (parseFloat(inp.value) || 0) + (+b.dataset.step);
  inp.value = Math.min(max, Math.max(min, v));
}));

/* ---------- ripple ---------- */
document.querySelectorAll('.btn').forEach(b => b.addEventListener('click', e => {
  const r = b.getBoundingClientRect(), s = document.createElement('span'), d = Math.max(r.width, r.height);
  s.className = 'ripple';
  s.style.cssText = `width:${d}px;height:${d}px;left:${e.clientX - r.left - d / 2}px;top:${e.clientY - r.top - d / 2}px`;
  b.appendChild(s); setTimeout(() => s.remove(), 600);
}));

/* ---------- confetti ---------- */
const cv = $('#confetti'), cx = cv.getContext('2d');
function confetti() {
  cv.width = innerWidth; cv.height = innerHeight;
  const cols = ['#6366f1', '#06b6d4', '#ec4899', '#f59e0b', '#34d399', '#8b5cf6'];
  const ps = Array.from({length: 110}, () => ({
    x: innerWidth / 2, y: innerHeight * .55, r: Math.random() * 6 + 3,
    vx: (Math.random() - .5) * 16, vy: Math.random() * -15 - 4,
    c: cols[Math.floor(Math.random() * cols.length)], rot: Math.random() * 6, vr: (Math.random() - .5) * .4
  }));
  let f = 0;
  (function draw() {
    cx.clearRect(0, 0, cv.width, cv.height);
    ps.forEach(p => {
      p.x += p.vx; p.y += p.vy; p.vy += .42; p.vx *= .99; p.rot += p.vr;
      cx.save(); cx.translate(p.x, p.y); cx.rotate(p.rot);
      cx.fillStyle = p.c; cx.globalAlpha = Math.max(0, 1 - f / 110);
      cx.fillRect(-p.r, -p.r / 2, p.r * 2, p.r); cx.restore();
    });
    if (++f < 110) requestAnimationFrame(draw); else cx.clearRect(0, 0, cv.width, cv.height);
  })();
}

/* ---------- helpers ---------- */
function clearErrors() {
  document.querySelectorAll('[data-e]').forEach(e => e.textContent = '');
  document.querySelectorAll('.inp.bad').forEach(e => e.classList.remove('bad'));
}
function showError(title, msg) {
  result.className = 'result show badbox';
  $('#rk').textContent = title; $('#rv').textContent = msg; $('#rmeta').innerHTML = '';
  $('#brk').classList.remove('show');
}
const history = [];
function addHistory(d) {
  history.unshift(d); if (history.length > 5) history.pop();
  $('#empty').style.display = 'none';
  $('#hist').innerHTML = history.map(h =>
    `<li><span>${h.sqft.toLocaleString()} sq ft &middot; ${h.beds} bd &middot; ${h.baths} ba</span><b>${h.price}</b></li>`).join('');
}

/* ---------- submit ---------- */
form.addEventListener('submit', async e => {
  e.preventDefault(); clearErrors();
  go.disabled = true; go.innerHTML = '<span class="spin"></span>Predicting...';
  const payload = Object.fromEntries(new FormData(form).entries());
  try {
    const res = await fetch('/predict', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload)});
    const d = await res.json();
    if (!res.ok) {
      Object.entries(d.errors || {}).forEach(([n, m]) => {
        const box = document.querySelector(`[data-e="${n}"]`); if (box) box.textContent = m;
        const inp = form.elements[n]; if (inp && inp.closest('.inp')) inp.closest('.inp').classList.add('bad');
      });
      showError('Please check your input', d.error || 'Some fields need attention.');
    } else {
      result.className = 'result show';
      $('#rk').textContent = 'Estimated Market Price';
      countUp($('#rv'), d.price);
      const ppsf = d.price / payload.Square_Footage;
      $('#rmeta').innerHTML =
        `<span class="chip">&#128207; ${money(ppsf)} per sq ft</span>` +
        `<span class="chip">&#128719; ${payload.Num_Bedrooms} bed &middot; ${payload.Num_Bathrooms} bath</span>` +
        `<span class="chip">&#127959; Built ${payload.Year_Built}</span>`;

      /* breakdown bars */
      const max = Math.max(...d.contributions.map(c => Math.abs(c.value)));
      $('#brkRows').innerHTML = d.contributions.map(c =>
        `<div class="row"><span>${c.label}</span><div class="track"><div class="bar ${c.value >= 0 ? 'p' : 'n'}" data-w="${Math.abs(c.value) / max * 100}"></div></div>
         <b class="${c.value >= 0 ? 'pos' : 'neg'}">${c.value >= 0 ? '+' : '\u2212'}${money(Math.abs(c.value))}</b></div>`).join('');
      $('#base').textContent = 'Model base value (intercept): ' + (d.intercept < 0 ? '\u2212' : '') + money(Math.abs(d.intercept)) + '. The feature contributions above plus this base give the final price.';
      $('#brk').classList.add('show');
      requestAnimationFrame(() => setTimeout(() =>
        document.querySelectorAll('.bar').forEach(b => b.style.width = b.dataset.w + '%'), 80));

      addHistory({sqft: +payload.Square_Footage, beds: payload.Num_Bedrooms, baths: payload.Num_Bathrooms, price: d.formatted});
      confetti();
      result.scrollIntoView({behavior: 'smooth', block: 'center'});
    }
  } catch (err) {
    showError('Connection problem', 'Could not reach the server. Please try again.');
  }
  go.disabled = false; go.innerHTML = '&#10024; Predict Price';
});

form.addEventListener('reset', () => {
  clearErrors(); result.className = 'result'; $('#brk').classList.remove('show');
  setTimeout(paintQ, 0);
});
</script>
</body>
</html>"""


# ----------------------------------------------------------------------------
# Routes
# ----------------------------------------------------------------------------
UNITS = {"Square_Footage": "sq ft", "Num_Bedrooms": "bedroom", "Num_Bathrooms": "bathroom",
         "Year_Built": "year", "Lot_Size": "acre", "Garage_Size": "car", "Neighborhood_Quality": "point"}

IMPACT = [
    {"label": label, "unit": UNITS[name], "effect": float(coef)}
    for (name, label, _, _, _), coef in zip(FEATURES, model.coef_)
]
PAGE = HTML.replace("__IMPACT__", json.dumps(IMPACT))


@app.route("/")
def home():
    return PAGE


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or request.form
    values, errors = [], {}

    for name, label, lo, hi, is_int in FEATURES:
        raw = data.get(name)
        if raw in (None, ""):
            errors[name] = f"{label} is required."
            continue
        try:
            val = float(raw)
        except (TypeError, ValueError):
            errors[name] = f"{label} must be a number."
            continue
        if not lo <= val <= hi:
            errors[name] = f"{label} must be between {lo:g} and {hi:g}."
            continue
        values.append(round(val) if is_int else val)

    if errors:
        return jsonify(error="Please correct the highlighted fields.", errors=errors), 422

    row = np.array([values], dtype=float)
    raw_price = float(model.predict(row)[0])
    price = max(raw_price, 0.0)

    contributions = [
        {"label": label, "value": float(coef * v)}
        for (name, label, *_), coef, v in zip(FEATURES, model.coef_, values)
    ]
    return jsonify(
        price=price,
        formatted="${:,.0f}".format(price),
        intercept=float(model.intercept_),
        contributions=contributions,
    )


@app.route("/health")
def health():
    return jsonify(status="ok")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
