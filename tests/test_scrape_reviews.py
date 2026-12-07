"""Offline tests for the HTML parsers in scrape_reviews.py.

The fixtures are small hand-written imitations of Amazon markup, not saved
Amazon pages. When Amazon changes its layout, save a real page with
--debug-html, check which parser broke, and add a fixture for the new shape.
"""

import scrape_reviews as sr

REVIEW_HTML = """
<div id="customer_review-R1" data-hook="review">
  <span class="a-profile-name">Jane</span>
  <a data-hook="review-title">
    <i data-hook="review-star-rating"><span class="a-icon-alt">4.0 out of 5 stars</span></i>
    <span class="a-letter-space"></span><span>Tastes great</span>
  </a>
  <span data-hook="review-date">Reviewed in the United States on May 1, 2025</span>
  <a data-hook="format-strip">Flavor Name: Classic Milk Tea Size: 25 Servings</a>
  <span data-hook="avp-badge">Verified Purchase</span>
  <span data-hook="review-body"><span>Smooth and creamy.</span></span>
  <span data-hook="helpful-vote-statement">3 people found this helpful</span>
</div>
"""


def test_parse_review():
    [r] = sr.parse_reviews_from_html(REVIEW_HTML, "X", 1)
    assert r.title == "Tastes great"  # not the "4.0 out of 5 stars" text
    assert r.rating == 4.0
    assert r.verified_purchase and r.helpful_votes == 3
    assert r.variant.startswith("Flavor Name: Classic Milk Tea")
    assert not hasattr(r, "author")  # reviewer names are never collected


def test_variants_classic_twister():
    html = """<script>var data = {
      "dimensionsDisplay" : ["Size", "Flavor Name"],
      "dimensionValuesDisplayData" : {"B001": ["25 Servings", "Classic Milk Tea"],
                                      "B002": ["10 Servings", "Taro Milk Tea"]},
      "other": 1};</script>"""
    vs = sr.parse_variants(html)
    assert [(v.asin, v.flavor, v.size) for v in vs] == [
        ("B001", "Classic Milk Tea", "25 Servings"),
        ("B002", "Taro Milk Tea", "10 Servings"),
    ]


def test_variants_index_form():
    html = """<script>{"variationValues": {"flavor_name": ["Matcha Latte", "Jasmine Milk Tea"],
                                           "size_name": ["25 Servings"]},
                       "asinVariationValues": {"B010": {"flavor_name": "1", "size_name": "0"},
                                               "B011": {"flavor_name": "0", "size_name": "0"}}}</script>"""
    vs = {v.asin: (v.flavor, v.size) for v in sr.parse_variants(html)}
    assert vs == {"B010": ("Jasmine Milk Tea", "25 Servings"), "B011": ("Matcha Latte", "25 Servings")}


def test_variants_swatches():
    html = """<ul id="variation_flavor_name">
      <li data-asin="B020" title="Click to select Oolong Milk Tea"></li>
      <li data-asin="B021"><span class="swatch-title-text-display">Honeydew Milk Tea</span></li>
    </ul>"""
    assert [(v.asin, v.flavor) for v in sr.parse_variants(html)] == [
        ("B020", "Oolong Milk Tea"),
        ("B021", "Honeydew Milk Tea"),
    ]


def test_product_rating():
    html = """<span id="acrPopover" title="4.2 out of 5 stars"></span>
              <span id="acrCustomerReviewText">1,234 ratings</span>"""
    assert sr.parse_product_rating(html) == (1234, 4.2)


def test_review_counts_both_formats():
    new = '<div data-hook="cr-filter-info-review-rating-count">1,234 total ratings, 210 with reviews</div>'
    old = '<div id="filter-info-section">Showing 1-10 of 87 reviews</div>'
    assert sr.parse_review_counts(new) == (1234, 210)
    assert sr.parse_review_counts(old) == (None, 87)


def test_list_flavors_sums_sizes(monkeypatch):
    product = """<span id="acrCustomerReviewText">500 ratings</span>
      <script>{"dimensionsDisplay": ["Flavor Name", "Size"],
               "dimensionValuesDisplayData": {"A1": ["Classic", "25"], "A2": ["Classic", "10"],
                                              "B1": ["Taro", "25"]}}</script>"""
    counts = {"A1": (300, 60), "A2": (50, 10), "B1": (150, 40)}

    def fake_get(self, url):
        if "/dp/" in url:
            return product
        asin = url.split("/product-reviews/")[1].split("/")[0]
        total, written = counts[asin]
        return f'<div data-hook="cr-filter-info-review-rating-count">{total} total ratings, {written} with reviews</div>'

    monkeypatch.setattr(sr.PageLoader, "get", fake_get)
    monkeypatch.setattr(sr, "PAUSE_RANGE", (0, 0))
    df, summary = sr.list_flavors("P", counts=True)
    assert summary["total_ratings"] == 500
    per_flavor = df.groupby("flavor")["written_reviews"].sum().to_dict()
    assert per_flavor == {"Classic": 70, "Taro": 40}
