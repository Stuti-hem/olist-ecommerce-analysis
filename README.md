# Olist E-Commerce Revenue, Trend & Cohort Retention Analysis

**Olist grew by finding new customers, not by keeping them.** Sales rose about 140% year on year, but only 3% of customers ever placed a second order.

This project uses Python (pandas) to analyse 96,478 delivered orders from Olist, a Brazilian online marketplace. It covers data preparation, monthly trends by state and category, and cohort retention.

**Tools:** Python, pandas, NumPy, Plotly, Matplotlib, Seaborn

**Companion project:** [Olist retention analysis in Snowflake SQL and Tableau](https://github.com/Stuti-hem/olist-retention-analysis), which looks at late deliveries, reviews and repeat buying.

## Key Findings

### 1. Growth was strong in 2017, then levelled off

- GMV (item price + freight) for Jan–Aug 2018 was about 140% higher than for Jan–Aug 2017.
- The peak was November 2017, the month of Black Friday: R$1.15M from 7,289 orders.
- In 2018, monthly GMV stayed between R$0.97M and R$1.13M. May–Aug was about 6% below Jan–Apr.

![Monthly item revenue, freight and distinct orders](charts/02_monthly_overall.png)

*Shaded months are incomplete and should not be read as real rises or falls in demand.*

### 2. Customers rarely come back

- Only 2,801 of 93,358 customers (3.00%) placed more than one delivered order.
- 2.3% reordered within 90 days and 3.1% within 180 days, across cohorts of at least 100 customers with a full follow-up window.
- In those larger cohorts, no more than about 0.7% of customers ordered again in any single later month.

![Monthly retention by acquisition cohort](charts/cohort_heatmap.png)

*Each row is a group of customers who first bought in the same month. Each column shows the share who ordered again that many months later. The 100% cell for December 2016 is a single customer.*

### 3. São Paulo is the largest market, and its share is growing

São Paulo made up 38% of item revenue overall, rising from 36% in 2017 to 40% in Jan–Aug 2018.

### 4. The category mix is shifting

Change in item revenue among the top eight categories, May–Aug vs Jan–Apr 2018:

| Category | Change |
|---|---|
| housewares | +58% |
| health_beauty | +28% |
| watches_gifts | +16% |
| bed_bath_table | -6% |
| furniture_decor | -9% |
| sports_leisure | -32% |
| cool_stuff | -39% |
| computers_accessories | -46% |

This compares different parts of the same year, so some of the change may be seasonal.

## Recommendation

With so few repeat buyers, sales depend heavily on finding new customers. A sensible next step is to test a second-purchase offer within the first 90 days, comparing customers who receive it with a similar group who don't.

## How It Works

| Script | What it does |
|---|---|
| `01_prepare_data.py` | Keeps delivered orders, totals payments per order before joining to avoid duplicates, and creates clean order and item datasets |
| `02_monthly_trends.py` | Tracks item revenue, freight, GMV and orders by month, state and category, and flags incomplete months |
| `03_cohort_retention.py` | Measures repeat purchase, monthly retention, and 90-day and 180-day repeat rates by cohort |

The scripts stop with an error if a join creates duplicate rows or if the state, category or cohort totals don't add up.

## Data Notes

- **Customers** are identified by `customer_unique_id`, because `customer_id` changes with every order.
- **Same-day orders:** a second order placed on the same day counts as a repeat purchase.
- **Trend period:** January 2017 to August 2018. The months outside this range are incomplete.
- **August 2018** ends on the 29th. It is included in the monthly trends, but not treated as a complete month for retention.
- **Recent cohorts** are left out of the 90-day and 180-day rates when some customers have not had the full window to return.

## How to Run Locally

1. Clone this repo and open its folder:

   ```bash
   git clone https://github.com/Stuti-hem/olist-ecommerce-analysis.git
   cd olist-ecommerce-analysis
   ```

2. Download the [Olist dataset from Kaggle](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) and place these six files in the folder:
   - `olist_orders_dataset.csv`
   - `olist_customers_dataset.csv`
   - `olist_order_payments_dataset.csv`
   - `olist_order_items_dataset.csv`
   - `olist_products_dataset.csv`
   - `product_category_name_translation.csv`

3. Create a virtual environment and install the libraries:

   ```bash
   python3 -m venv venv
   source venv/bin/activate
   pip install pandas numpy matplotlib seaborn plotly
   ```

   On Windows, activate it with `venv\Scripts\activate` instead.

4. Run the scripts in order:

   ```bash
   python 01_prepare_data.py
   python 02_monthly_trends.py
   python 03_cohort_retention.py
   ```

Tables are saved in `outputs/` and charts in `charts/`.
