# Boba Protein Sentiment Analysis (Amazon Reviews)

## Overview
This project analyzes Amazon customer reviews for **Boba Protein** with the goal of answering two core questions:

1. **How do customers feel about the brand overall?** (sentiment)
2. **How do the two flavors compare?** (ratings + sentiment + themes)

I built a lightweight pipeline to collect review data from Amazon, clean and structure it in a dataset, and then apply **VADER sentiment analysis** + exploratory analysis to uncover trends over time and differences between products.

## Repository Layout
| Path | What it is |
|------|------------|
| `scrape_reviews.py` | Command-line scraper: fetches reviews for an ASIN and writes a CSV |
| `scrape_site_reviews.py` | Command-line scraper: fetches reviews from bobateaprotein.com (Okendo) and writes a CSV in the same format |
| `sentiment_analysis.ipynb` | Cleaning, EDA, VADER sentiment, and word clouds (reads the CSV only) |
| `data/amazon_reviews_B07HRJ2VPK.csv` | The 100-review sample from September 2025 (reviewer names removed) |
| `tests/` | Offline tests for both scrapers (`python -m pytest tests`) |
| `requirements.txt` | Python dependencies |

## Business Questions
- What is **overall customer sentiment** for Boba Protein?
- Are there meaningful differences between flavors in:
  - **average rating**
  - **sentiment**
  - common themes in review text?
- Does sentiment change across time (monthly)?
- Does sentiment meaningfully align with star ratings?

## Data Source
**Amazon product reviews** for ASIN: `B07HRJ2VPK`

The dataset used in the notebook contains:
- **100 reviews total**
- Two variants/flavors:
  - **Classic Milk Tea** (55 reviews)
  - **Vietnamese Coffee** (45 reviews)

Fields collected/created include:
- `rating`, `title`, `body`, `date_text`, `verified_purchase`, `helpful_votes`, `variant`
- Reviewer names are **not** stored. The `title` column is empty in the 2025 sample: the original scraper captured the star text in its place (fixed in `scrape_reviews.py`).
- Engineered columns: `Flavor`, `Date`, `Month`, `sent_compound`, `sent_label`

## Methods

### 1) Data Collection (Scraping)
- Implemented an Amazon review scraper with:
  - Requests-based parsing (where possible)
  - **Selenium fallback** (became the main driver due to dynamic content / banners)
- Parsed review elements including rating, review title/body, date, and variant info.
- Saved results to a CSV; the notebook reads that file, so you can rerun the analysis without scraping again.
- Added a second scraper for the brand's own site (see [Brand-site reviews](#collect-reviews-from-bobateaproteincom)).

### 2) Cleaning & Feature Engineering
- Converted rating strings → numeric ratings
- Extracted dates into `Date` and `Month`
- Normalized flavor labels into a clean `Flavor` field

### 3) Sentiment Analysis
- Used **NLTK VADER** to compute a sentiment score per review (`sent_compound`)
- Added a domain-tuned lexicon update to better capture food/drink language (e.g., “creamy,” “chalky,” “chemical”)
- Converted compound scores into labels using standard VADER thresholds:
  - `pos` ≥ 0.05  
  - `neg` ≤ -0.05  
  - otherwise `neu`

### 4) Exploratory Analysis & Visualization
- Rating distributions and summary stats by flavor
- Review volume over time (monthly)
- Monthly sentiment shifts overall and by flavor
- Word clouds (per flavor) after removing common/boilerplate terms and brand/category words

## Key Results

### Ratings Summary
**Overall**
- **Average rating:** **3.93**
- **Most common rating (mode):** **5.0**

**By Flavor (mean rating)**
| Flavor | Avg Rating |
|-------|------------|
| Classic Milk Tea | **4.15** |
| Vietnamese Coffee | **3.67** |

**Interpretation**
- Classic Milk Tea reviews are **higher on average** and appeared more consistently high.
- Vietnamese Coffee reviews are **lower on average** and more spread out (more mixed feedback).

### Sentiment Summary (VADER)
- `sent_compound` mean: **~0.63**
- `sent_compound` median: **~0.88**

**Interpretation**
- Overall sentiment is **positive**, with a strong positive median.
- A smaller number of negative reviews appear to pull the mean downward.

### Sentiment vs Rating Alignment
- **Correlation between VADER compound sentiment and star rating:** **~0.656**

**Interpretation**
- Sentiment and star ratings are **moderately positively correlated**, suggesting that sentiment scoring is generally consistent with how customers rated the product.

A quick cross-check using rating bins showed:
- High ratings were overwhelmingly associated with positive sentiment.
- Low/mid ratings included a larger share of negative/neutral sentiment.

### Helpful-Vote Weighting
Weighting each review by `helpful_votes + 1` lowers Classic Milk Tea's weighted rating from **4.15 to ~3.89**. Its critical reviews drew more "helpful" votes than its five-star ones.

### Trends Over Time (Monthly)
Monthly analysis suggests:
- Review volume increases during summer months.
- Sentiment shifts month-to-month and shows **declining sentiment during higher-volume periods**, which may reflect broader adoption and more mixed opinions as more people try the product (hypothesis, not causal).

Flavor-level monthly charts were also generated to compare:
- **Sentiment by flavor over time**
- **Review volume by flavor over time**

### Text Themes (Word Clouds)
After filtering out boilerplate and category/brand terms, the word clouds suggest:
- **Classic Milk Tea** is dominated by more consistently positive descriptors.
- **Vietnamese Coffee** still contains many positive descriptors, but surfaced a few more negative cues (e.g., “artificial,” “unfortunately”), aligning with its lower average rating and more mixed feedback.

## Conclusion
- Boba Protein’s reviews show **overall positive sentiment**, and the most common rating is **5 stars**.
- **Classic Milk Tea** outperforms Vietnamese Coffee in:
  - average star rating (**4.15 vs 3.67**)
  - consistency of ratings over time (observational)
- Sentiment scoring aligns reasonably well with customer star ratings (**corr ≈ 0.656**).

## Recommendations / Next Steps
To strengthen this analysis for product and marketing decision-making:
1. **Segment review themes** (topic modeling or clustering) by flavor to quantify recurring complaints/praises.
2. Compute **sentiment by flavor** with confidence intervals or bootstrapping to compare differences more formally.
3. Analyze review text for **specific drivers** of lower ratings in Vietnamese Coffee (sweetness, aftertaste, mixability, etc.).
4. If available, connect to **sales / return / repeat purchase** metrics to see if online sentiment reflects customer behavior.

## How to Run
```bash
git clone <this repo> && cd amz-reviews-sentiment
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Explore the data (no scraping needed)
```bash
jupyter lab sentiment_analysis.ipynb
```
The notebook reads `data/amazon_reviews_B07HRJ2VPK.csv` and writes `data/amazon_reviews_with_sentiment.csv` (git-ignored).

### See which flavors a product has
```bash
python scrape_reviews.py --list-flavors --method selenium --login-wait 120
```
This prints each flavor with its ASIN(s), its total star ratings, and how many of those are **written reviews**. Only written reviews can be scraped. Counts are summed across sizes, and the per-variant table is saved to `data/flavors_<ASIN>.csv`. Add `--no-counts` for just the flavor list (one page load instead of one per variant).

### Collect fresh reviews
Needs Google Chrome; Selenium downloads a matching driver automatically.
```bash
python scrape_reviews.py --asin B07HRJ2VPK --pages 10 --method selenium
```
Useful flags:
- `--login-wait 120`: Amazon now often asks you to sign in before it shows all reviews. This keeps the Chrome window open so you can sign in **by hand**. The script never sees or stores your credentials.
- `--headless`: run Chrome without a window. Amazon is more likely to block this.
- `--debug-html debug_html/`: save the HTML of any page that parsed to zero reviews, for when Amazon changes its markup.
- `--out path.csv`: choose the output file (default `data/amazon_reviews_<ASIN>.csv`).

> **Note:** Amazon's Conditions of Use restrict automated access, and its markup changes often, so the selectors may need updating. Keep runs small and slow, and use this for personal research only.

### Collect reviews from bobateaprotein.com
The brand's Shopify store shows its reviews with Okendo, which serves them as JSON, so this scraper needs no browser:
```bash
python scrape_site_reviews.py --list-products --match "whey protein"
```
```bash
python scrape_site_reviews.py --products classic-milk-tea vietnamese-coffee
```
- `--list-products`: print each product's review count and average rating, then exit.
- `--products HANDLE ...` or `--match TEXT`: choose products by handle, or by text in the name (default: every product, merch included).
- `--max-reviews N`: keep only the newest N reviews per product (default: all).
- `--delay 1.0`: seconds between requests. `--out path.csv` (default `data/site_reviews_<date>.csv`).

The CSV has the Amazon columns plus `source` (`site`) and `product` (the full product name). `variant` is written as `Flavor Name: Classic Milk Tea`, and `date_text` as `Reviewed on December 14, 2026`, so the notebook's `clean()` reads both files unchanged. `asin` is empty. Reviewer names are not stored.

> **Note:** Reviews on a brand's own site are moderated by the brand and skew positive (Classic Milk Tea averages 4.81 there against 4.15 in the Amazon sample), and some are marked as incentivized. Keep that in mind when comparing the two sources.
