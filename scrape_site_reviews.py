#!/usr/bin/env python3
"""Scrape product reviews from bobateaprotein.com and save them to a CSV.

The store runs on Shopify and shows its reviews with Okendo, so everything
comes from two public JSON endpoints and no HTML parsing is needed:

* ``https://bobateaprotein.com/products.json`` lists the product catalog.
* ``https://api.okendo.io/v1/stores/<store>/products/shopify-<id>/reviews``
  returns a product's reviews, newest first, 100 at a time, with a
  ``nextUrl`` that points to the next page.

The output uses the same columns as the Amazon CSV from ``scrape_reviews.py``
plus ``source`` ("site") and ``product`` (the product's full name), so the
analysis notebook can read both files the same way:

* ``variant`` is written as ``Flavor Name: <flavor> Size: <size> Servings``,
  where the flavor is the product name without its line suffix
  ("Classic Milk Tea Whey Protein" -> "Classic Milk Tea").
* ``date_text`` is written as ``Reviewed on December 14, 2026``.
* ``asin`` is empty: these products are not Amazon listings.

Reviewer names are not collected.

Examples:
    python scrape_site_reviews.py --list-products
    python scrape_site_reviews.py --match "whey protein"
    python scrape_site_reviews.py --products classic-milk-tea vietnamese-coffee --max-reviews 500
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
import time
from dataclasses import asdict, dataclass, fields
from datetime import date, datetime
from pathlib import Path
from urllib.parse import urljoin

import pandas as pd
import requests

log = logging.getLogger("scrape_site_reviews")

SITE_URL = "https://bobateaprotein.com"
OKENDO_API = "https://api.okendo.io/v1"
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0.0.0 Safari/537.36"
)
REQUEST_TIMEOUT = 20
PAGE_SIZE = 100  # the most reviews Okendo returns per request
DEFAULT_DELAY = 1.0  # seconds to wait between requests
MAX_RETRIES = 4

# Okendo's store ID ("subscriberId") is in its settings JSON on every page,
# and in its API and image URLs on pages that show reviews.
_UUID = r"([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})"
STORE_ID_RE = re.compile(
    rf'"subscriberId"\s*:\s*"{_UUID}"|okendo\.io/(?:v1/stores|images)/{_UUID}', re.I
)

# Product-line suffixes removed from a product name to get its flavor.
# Longest first, so "Clear Whey Protein" wins over "Whey Protein".
LINE_SUFFIXES = (
    "Clear Whey Protein",
    "Clear Protein",
    "Whey Protein",
    "High Stim Pre-Workout",
    "Non-Stim Pre-Workout",
    "Pre-Workout",
    "Collagen",
    "Hydration",
)


@dataclass
class Review:
    # Same columns, in the same order, as scrape_reviews.Review ...
    asin: str
    page: int
    review_id: str | None
    title: str
    rating: float | None
    date_text: str
    body: str
    verified_purchase: bool
    helpful_votes: int
    variant: str
    # ... plus where the review came from.
    source: str
    product: str


COLUMNS = [f.name for f in fields(Review)]


@dataclass
class Product:
    id: int
    handle: str
    title: str


# --------------------------------------------------------------------------
# Parsing (pure functions, tested offline)
# --------------------------------------------------------------------------


def flavor_from_title(title: str) -> str:
    """"Classic Milk Tea Whey Protein" -> "Classic Milk Tea".

    Names without a known line suffix (merch, bundles) are returned as-is.
    """
    title = title.strip()
    for suffix in LINE_SUFFIXES:
        if title.lower().endswith(" " + suffix.lower()):
            return title[: -len(suffix)].strip()
    return title


def format_variant(flavor: str, size: str | None) -> str:
    """Build a variant string the notebook's Amazon regex can read."""
    size = (size or "").strip()
    if not size or size.lower() == "default title":
        return f"Flavor Name: {flavor}"
    if size.isdigit():
        size = f"{size} Servings"
    return f"Flavor Name: {flavor} Size: {size}"


def format_date(iso: str | None) -> str:
    """"2026-12-14T19:24:26.037Z" -> "Reviewed on December 14, 2026"."""
    if not iso:
        return ""
    try:
        d = datetime.fromisoformat(iso.replace("Z", "+00:00"))
    except ValueError:
        return ""
    return f"Reviewed on {d:%B} {d.day}, {d.year}"


def parse_review(raw: dict, page: int, product_title: str | None = None) -> Review:
    """Turn one Okendo review object into a Review row."""
    product = product_title or raw.get("productName") or ""
    rating = raw.get("rating")
    reviewer = raw.get("reviewer") or {}
    return Review(
        asin="",
        page=page,
        review_id=raw.get("reviewId"),
        title=(raw.get("title") or "").strip(),
        rating=float(rating) if rating is not None else None,
        date_text=format_date(raw.get("dateCreated")),
        body=(raw.get("body") or "").strip(),
        verified_purchase=bool(reviewer.get("isVerified", False)),
        helpful_votes=int(raw.get("helpfulCount") or 0),
        variant=format_variant(flavor_from_title(product), raw.get("productVariantName")),
        source="site",
        product=product,
    )


def parse_products(data: dict) -> list[Product]:
    """Products from one page of Shopify's /products.json."""
    return [
        Product(id=int(p["id"]), handle=p["handle"], title=p["title"].strip())
        for p in data.get("products", [])
    ]


def find_store_id(html: str) -> str | None:
    """The Okendo store ID that the storefront embeds in its pages."""
    m = STORE_ID_RE.search(html)
    return (m.group(1) or m.group(2)) if m else None


# --------------------------------------------------------------------------
# HTTP
# --------------------------------------------------------------------------


class Client:
    """A requests session that waits between calls and retries on 429/5xx."""

    def __init__(self, delay: float = DEFAULT_DELAY):
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": USER_AGENT})
        self.delay = delay
        self._last = 0.0

    def get(self, url: str, accept: str = "application/json", **params) -> requests.Response:
        for attempt in range(MAX_RETRIES + 1):
            wait = self.delay - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            try:
                resp = self.session.get(
                    url, params=params or None, headers={"Accept": accept}, timeout=REQUEST_TIMEOUT
                )
            except requests.RequestException as exc:
                if attempt == MAX_RETRIES:
                    raise
                log.warning("%s: %s (retrying)", url, exc)
            else:
                if resp.status_code != 429 and resp.status_code < 500:
                    resp.raise_for_status()
                    return resp
                if attempt == MAX_RETRIES:
                    resp.raise_for_status()
                log.warning("%s: HTTP %s (retrying)", url, resp.status_code)
            time.sleep(2**attempt * max(self.delay, 1.0))
        raise RuntimeError("unreachable")


def list_products(client: Client) -> list[Product]:
    products: list[Product] = []
    page = 1
    while True:
        data = client.get(f"{SITE_URL}/products.json", limit=250, page=page).json()
        batch = parse_products(data)
        if not batch:
            return products
        products.extend(batch)
        page += 1


def discover_store_id(client: Client, product: Product | None) -> str:
    """Read the Okendo store ID from a product page (or the home page)."""
    urls = [f"{SITE_URL}/products/{product.handle}"] if product else []
    urls.append(SITE_URL)
    for url in urls:
        # Asked for JSON, Shopify serves the page without Okendo's embedded data.
        store_id = find_store_id(client.get(url, accept="text/html").text)
        if store_id:
            log.info("Okendo store ID: %s", store_id)
            return store_id
    raise RuntimeError("could not find the Okendo store ID on the site; pass --store-id")


def product_api_url(store_id: str, product: Product) -> str:
    return f"{OKENDO_API}/stores/{store_id}/products/shopify-{product.id}"


def fetch_review_count(client: Client, store_id: str, product: Product) -> tuple[int, float | None]:
    """(review count, average rating) from Okendo's aggregate endpoint."""
    data = client.get(product_api_url(store_id, product) + "/review_aggregate").json()
    agg = data.get("reviewAggregate") or {}
    count = int(agg.get("reviewCount") or 0)
    total = agg.get("reviewRatingValuesTotal") or 0
    return count, (round(total / count, 2) if count else None)


def fetch_reviews(
    client: Client, store_id: str, product: Product, max_reviews: int | None = None
) -> list[Review]:
    """All reviews of one product (or the newest max_reviews), newest first."""
    url: str | None = product_api_url(store_id, product) + f"/reviews?limit={PAGE_SIZE}"
    reviews: list[Review] = []
    page = 0
    while url:
        page += 1
        data = client.get(url).json()
        for raw in data.get("reviews", []):
            reviews.append(parse_review(raw, page, product.title))
            if max_reviews and len(reviews) >= max_reviews:
                return reviews
        next_url = data.get("nextUrl")
        url = urljoin(OKENDO_API + "/", next_url.lstrip("/")) if next_url else None
    return reviews


# --------------------------------------------------------------------------
# Running
# --------------------------------------------------------------------------


def select_products(
    products: list[Product], handles: list[str] | None, match: str | None
) -> list[Product]:
    if handles:
        by_handle = {p.handle: p for p in products}
        missing = [h for h in handles if h not in by_handle]
        if missing:
            raise SystemExit(f"unknown product handle(s): {', '.join(missing)} (see --list-products)")
        return [by_handle[h] for h in handles]
    if match:
        needle = match.lower()
        return [p for p in products if needle in p.title.lower() or needle in p.handle]
    return products


def scrape(
    client: Client, store_id: str, products: list[Product], max_reviews: int | None = None
) -> pd.DataFrame:
    rows: list[dict] = []
    seen: set[str] = set()
    for i, product in enumerate(products, 1):
        reviews = fetch_reviews(client, store_id, product, max_reviews)
        new = [r for r in reviews if r.review_id not in seen]
        seen.update(r.review_id for r in new if r.review_id)
        rows.extend(asdict(r) for r in new)
        log.info("[%d/%d] %s: %d reviews", i, len(products), product.title, len(new))
    return pd.DataFrame(rows, columns=COLUMNS)


def print_product_table(client: Client, store_id: str, products: list[Product]) -> None:
    rows = []
    for p in products:
        count, avg = fetch_review_count(client, store_id, p)
        rows.append({"handle": p.handle, "product": p.title, "reviews": count, "avg_rating": avg})
    df = pd.DataFrame(rows).sort_values("reviews", ascending=False)
    with pd.option_context("display.max_rows", None, "display.width", 200):
        print(df.to_string(index=False))
    print(f"\nTotal: {df['reviews'].sum()} reviews across {len(df)} products")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--products", nargs="+", metavar="HANDLE",
                   help="product handles to scrape, e.g. classic-milk-tea (default: all)")
    p.add_argument("--match", help="only products whose name or handle contains this text")
    p.add_argument("--max-reviews", type=int, default=None,
                   help="newest reviews to keep per product (default: all)")
    p.add_argument("--delay", type=float, default=DEFAULT_DELAY,
                   help=f"seconds between requests (default: {DEFAULT_DELAY})")
    p.add_argument("--store-id", help="Okendo store ID (default: read it from the site)")
    p.add_argument("--out", type=Path, help="output CSV (default: data/site_reviews_<date>.csv)")
    p.add_argument("--list-products", action="store_true",
                   help="print each product's review count and average rating, then exit")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(levelname)s %(message)s")

    client = Client(delay=args.delay)
    products = select_products(list_products(client), args.products, args.match)
    if not products:
        log.error("no products selected")
        return 1
    store_id = args.store_id or discover_store_id(client, products[0])

    if args.list_products:
        print_product_table(client, store_id, products)
        return 0

    df = scrape(client, store_id, products, args.max_reviews)
    if df.empty:
        log.error("no reviews found")
        return 1

    out = args.out or Path("data") / f"site_reviews_{date.today():%Y-%m-%d}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    log.info("Saved %d reviews from %d products to %s", len(df), df["product"].nunique(), out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
