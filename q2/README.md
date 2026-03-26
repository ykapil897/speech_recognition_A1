<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <title>Q2 — Disentangled Speaker Recognition</title>
    <style>
        body {
            font-family: Arial, sans-serif;
            margin: 40px;
            line-height: 1.6;
        }
        h1, h2, h3 {
            color: #2c3e50;
        }
        code {
            background: #f4f4f4;
            padding: 4px 6px;
            border-radius: 5px;
        }
        pre {
            background: #f4f4f4;
            padding: 10px;
            border-radius: 5px;
            overflow-x: auto;
        }
        table {
            border-collapse: collapse;
            width: 60%;
        }
        table, th, td {
            border: 1px solid #ccc;
            padding: 8px;
        }
        th {
            background-color: #eee;
        }
    </style>
</head>

<body>

<h1>Q2 — Disentangled Speaker Recognition</h1>

<h2>Overview</h2>
<p>
This project implements <b>environment-agnostic speaker recognition</b> using disentangled representation learning.
We reproduce the paper’s method and propose an improvement using <b>adaptive gating</b>.
</p>

---

<h2>Setup</h2>

<h3>Environment</h3>
<pre>
python3.10+
pip install torch torchaudio numpy pandas matplotlib scikit-learn
</pre>

<h3>Dataset Structure</h3>
<pre>
src/data/voxceleb_subset/
├── id10270/
│   ├── video1/
│   │   ├── 00001.wav
│   │   └── ...
│   └── video2/
</pre>

<ul>
<li>Speaker = <code>idXXXXX</code></li>
<li>Environment proxy = <code>video folder</code></li>
</ul>

---

<h2>Training</h2>

<h3>1. Baseline Training</h3>
<pre>
python train.py
</pre>
<p>Checkpoint: <code>results/checkpoints/baseline.pth</code></p>

<h3>2. Disentangler (Paper Method)</h3>
<pre>
python -m train
</pre>
<p>Checkpoint: <code>results/checkpoints/improved_disentangler.pth</code></p>

<h3>3. Gated Disentangler (Improvement)</h3>
<p>Use: <code>src/models/disentangler_gated.py</code></p>
<pre>
python -m train
</pre>
<p>Checkpoint: <code>results/checkpoints/gated_disentangler.pth</code></p>

---

<h2>Evaluation</h2>
<pre>
python eval.py
</pre>

<p>Outputs:</p>
<pre>
results/tables/results.csv
results/tables/results_gated.csv
results/plots/eer.png
results/plots/tsne.png
results/plots/eer_gated.png
results/plots/tsne_gated.png
</pre>

---

<h2>Metrics</h2>
<ul>
<li>EER (Equal Error Rate)</li>
<li>Cosine similarity between embeddings</li>
</ul>

---

<h2>Checkpoint Mapping</h2>

<table>
<tr><th>Model</th><th>Checkpoint</th></tr>
<tr><td>Baseline</td><td>baseline.pth</td></tr>
<tr><td>Disentangler</td><td>improved_disentangler.pth</td></tr>
<tr><td>Gated</td><td>gated_disentangler.pth</td></tr>
</table>

---

<h2>Config Example</h2>
<pre>
batch_size: 16
lr: 0.0001

lambda_spk: 1.0
lambda_recon: 0.5
lambda_env: 0.5
lambda_adv: 0.1
lambda_corr: 0.1
</pre>

---

<h2>Notes</h2>
<ul>
<li>Triplet sampling uses same speaker across same/different videos</li>
<li>Video folder acts as environment proxy</li>
<li>Gated model improves flexibility over fixed split</li>
</ul>

---

<h2>Limitations</h2>
<ul>
<li>Small dataset</li>
<li>Simple CNN backbone</li>
<li>Reduced training epochs</li>
</ul>

---

<h2>Reproducibility</h2>
<pre>
pip install -r requirements.txt
python -m train
python eval.py
</pre>

---

<h2>Final Output</h2>
<pre>
results/
├── tables/results.csv
├── plots/eer.png
├── plots/tsne.png
├── checkpoints/
</pre>

---

<h2>Contribution</h2>
<ul>
<li>Implemented paper method</li>
<li>Added adaptive gating disentangler</li>
<li>Compared baseline vs disentangled vs improved</li>
</ul>

</body>
</html>