"""Offline tests for scrape_site_reviews.py.

The review fixture follows the shape of a real Okendo storefront API
response (December 2026), with the reviewer name replaced.
"""

import re

import pandas as pd

import scrape_reviews
import scrape_site_reviews as ss

OKENDO_REVIEW = {
    "reviewId": "c4528e0b-cd24-4f24-af46-6203b7f465f3",
    "productId": "shopify-5429726970023",
    "productHandle": "classic-milk-tea",
    "productName": "Classic Milk Tea Whey Protein",
    "productVariantName": "25",
    "title": " Great with milk or water ",
    "body": "Not chalky like many other protein powders. ",
    "rating": 5,
    "dateCreated": "2026-12-04T19:24:26.037Z",
    "helpfulCount": 2,
    "reviewer": {"displayName": "Test R.", "isVerified": True},
}


def test_columns_extend_amazon_columns():
    assert ss.COLUMNS == scrape_reviews.COLUMNS + ["source", "product"]


def test_parse_review():
    r = ss.parse_review(OKENDO_REVIEW, page=1)
    assert r.review_id == OKENDO_REVIEW["reviewId"]
    assert r.title == "Great with milk or water"
    assert r.body == "Not chalky like many other protein powders."
    assert r.rating == 5.0
    assert r.date_text == "Reviewed on December 4, 2026"
    assert r.verified_purchase and r.helpful_votes == 2
    assert r.variant == "Flavor Name: Classic Milk Tea Size: 25 Servings"
    assert r.source == "site" and r.product == "Classic Milk Tea Whey Protein"
    assert r.asin == ""
    assert "Test R." not in str(r)  # reviewer names are never collected


def test_parse_review_missing_fields():
    r = ss.parse_review({"reviewId": "x", "productName": "Logo Shaker"}, page=3)
    assert r.rating is None and r.date_text == "" and r.helpful_votes == 0
    assert not r.verified_purchase
    assert r.variant == "Flavor Name: Logo Shaker" and r.page == 3


def test_flavor_from_title():
    assert ss.flavor_from_title("Classic Milk Tea Whey Protein") == "Classic Milk Tea"
    assert ss.flavor_from_title("Strawberry Yogurt Clear Whey Protein") == "Strawberry Yogurt"
    assert ss.flavor_from_title("Lychee Refresher Clear Protein") == "Lychee Refresher"
    assert ss.flavor_from_title("Lychee High Stim Pre-Workout") == "Lychee"
    assert ss.flavor_from_title("Lychee Oolong Collagen") == "Lychee Oolong"
    assert ss.flavor_from_title("Boba Frother") == "Boba Frother"


def test_notebook_parsing_reads_site_rows():
    """The notebook's Amazon regexes must also work on site rows."""
    rows = [ss.parse_review(OKENDO_REVIEW, 1), ss.parse_review({"productName": "Thai Tea Whey Protein"}, 1)]
    df = pd.DataFrame([vars(r) for r in rows])
    flavor = df["variant"].str.extract(r"Flavor Name:\s*(.*?)\s*(?:Size:|$)")[0].str.strip()
    assert flavor.tolist() == ["Classic Milk Tea", "Thai Tea"]
    dates = pd.to_datetime(df["date_text"].str.extract(r"on (.+)$")[0], format="%B %d, %Y", errors="coerce")
    assert dates.iloc[0] == pd.Timestamp("2026-12-04")


def test_find_store_id():
    html = '<script src="https://api.okendo.io/v1/stores/7fb7adca-b018-490c-b8f1-3ddd88bd2acd/products/x">'
    assert ss.find_store_id(html) == "7fb7adca-b018-490c-b8f1-3ddd88bd2acd"
    settings = '<script id="oke-surveys-settings">{"subscriberId":"7fb7adca-b018-490c-b8f1-3ddd88bd2acd"}'
    assert ss.find_store_id(settings) == "7fb7adca-b018-490c-b8f1-3ddd88bd2acd"
    assert ss.find_store_id("<html></html>") is None


def test_select_products():
    products = ss.parse_products({"products": [
        {"id": 1, "handle": "classic-milk-tea", "title": "Classic Milk Tea Whey Protein"},
        {"id": 2, "handle": "lychee-pre-workout", "title": "Lychee Pre-Workout"},
    ]})
    assert [p.id for p in ss.select_products(products, None, "whey")] == [1]
    assert [p.id for p in ss.select_products(products, ["lychee-pre-workout"], None)] == [2]
    assert len(ss.select_products(products, None, None)) == 2


class FakeClient:
    """Serves canned Okendo pages keyed by URL."""

    def __init__(self, pages):
        self.pages = pages
        self.urls = []

    def get(self, url, accept=None, **params):
        self.urls.append(url)
        data = self.pages[url]
        return type("Resp", (), {"json": lambda self: data})()


def test_fetch_reviews_follows_next_url_and_caps():
    product = ss.Product(id=5, handle="taro-milk-tea", title="Taro Milk Tea Whey Protein")
    base = ss.product_api_url("S", product)
    first = base + f"/reviews?limit={ss.PAGE_SIZE}"
    nxt = "/stores/S/products/shopify-5/reviews?limit=100&lastEvaluated=abc"
    client = FakeClient({
        first: {"reviews": [{"reviewId": "a"}, {"reviewId": "b"}], "nextUrl": nxt},
        ss.OKENDO_API + nxt: {"reviews": [{"reviewId": "c"}]},
    })
    reviews = ss.fetch_reviews(client, "S", product)
    assert [r.review_id for r in reviews] == ["a", "b", "c"]
    assert [r.page for r in reviews] == [1, 1, 2]
    assert all(re.match(r"Flavor Name: Taro Milk Tea", r.variant) for r in reviews)

    client.urls.clear()
    assert len(ss.fetch_reviews(client, "S", product, max_reviews=2)) == 2
    assert client.urls == [first]  # stopped without fetching page 2
