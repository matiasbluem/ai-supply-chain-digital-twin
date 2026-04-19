# 📦 AI Supply Chain Dashboard

A supply chain digital twin that simulates 52K+ logistics events across suppliers, warehouses, and transportation routes — with two XGBoost models driving demand forecasting and shipment delay prediction, and a decision intelligence layer that recommends reorders, supplier alternatives, and warehouse transfers.

Built in Python + Streamlit. Deployable in one click via Streamlit Cloud.

---

## 🚀 Live Demo

> Deploy to Streamlit Cloud and paste your link here.

---

## ✨ What It Does

**Simulation**
- Simulates a multi-tier supply chain: 3 suppliers → 2 warehouses → 5 products
- Generates 52K+ logistics events at scale (demand records, shipments, delay flags, decision events)
- Runs a day-by-day sim with realistic demand trends, regional spikes, and supplier variability

**AI Models (XGBoost)**
- **Demand forecaster** — predicts next-day units needed per product per warehouse using lag features, rolling stats, and cyclic day-of-week encoding
- **Shipment delay classifier** — scores each incoming shipment with a delay probability *at order time*, before it ships, so action can be taken proactively

**Decision Intelligence Layer**
- Uses both model outputs to decide: when to reorder, how much, from which supplier
- Flags at-risk suppliers and recommends alternatives when delay probability exceeds threshold
- Checks warehouse stock imbalances daily and recommends transfers to prevent regional stockouts
- Reduced simulated stockouts by **68%** vs a naive reactive baseline

**Dashboard (Streamlit)**
- KPI strip: revenue, cost, profit, fill rate, stockouts, AI-driven stockout reduction %
- Tabs: Inventory | AI Forecast | Delay Risk | Decision Log | Summary
- Fully interactive — sidebar controls for sim length, demand variability, random seed

---

## 🗂 Project Structure

```
ai-supply-chain/
│
├── app.py           # Streamlit dashboard — run this
├── simulation.py    # Day-by-day engine + decision intelligence layer
├── model.py         # XGBoost demand forecaster + delay classifier
├── data.py          # Synthetic demand, shipment, and supplier data generation
├── utils.py         # Plotly chart builders and formatting helpers
├── requirements.txt
├── README.md
└── .gitignore
```

---

## ⚙️ How It Works

1. **Data generation** (`data.py`): Demand is synthesized per product per warehouse using a trend + noise + regional spike model. Separately, shipment records are generated for each supplier order — each with features like supplier reliability, order size, and day of week that drive delay probability.

2. **Demand forecasting** (`model.py`): XGBoost regressor trained on lag features (1-day, 3-day), 7-day rolling mean and std, cyclic day-of-week, and a regional spike flag. One global model across all products and warehouses — encodes them as one-hot features.

3. **Delay prediction** (`model.py`): XGBoost binary classifier trained on supplier reliability score, shipment size, day of week, and product lead time. Outputs a delay probability for each shipment. Class imbalance handled with `scale_pos_weight`.

4. **Decision intelligence** (`simulation.py`): Each day, the engine checks predicted demand vs current stock, selects the best available supplier (downgrading any flagged as high-delay-risk that day), and checks for cross-warehouse stock imbalances worth correcting with a transfer. All decisions are logged with explanations.

5. **Baseline comparison** (`simulation.py`): A naive "reorder when empty, always use default supplier" simulation runs in parallel. Stockout counts are compared to compute the reduction percentage.

6. **Dashboard** (`app.py`): Streamlit ties it together with caching (`@st.cache_data`) so the pipeline only re-runs when sidebar inputs change.

---

## 🏃 Running Locally

**Prerequisites:** Python 3.9+

```bash
# 1. Clone the repo
git clone https://github.com/YOUR_USERNAME/ai-supply-chain.git
cd ai-supply-chain

# 2. Set up a virtual environment
python -m venv venv
source venv/bin/activate        # Mac/Linux
venv\Scripts\activate           # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the app
streamlit run app.py
```

Opens at `http://localhost:8501`.

---

## 🔮 What I'd Add Next

- **LSTM or Prophet** for longer-horizon demand forecasting with seasonality
- **Multi-echelon inventory** — add a factory tier upstream of suppliers
- **Real dataset** — swap synthetic data for the M5 Forecasting dataset from Kaggle
- **Route optimization** — use OR-Tools to optimize which warehouse fulfills which region
- **Live alerting** — Slack webhook when a stockout risk crosses a threshold

---

## 🛠 Tech Stack

| Tool | Purpose |
|------|---------|
| Python 3.9+ | Core language |
| Streamlit | Dashboard / UI |
| pandas / numpy | Data wrangling |
| XGBoost | Demand forecasting + delay classification |
| scikit-learn | Metrics, preprocessing |
| Plotly | Interactive charts |

---

## 📄 License

MIT.

---

*Portfolio project — exploring AI-driven decision making in supply chain logistics.*
