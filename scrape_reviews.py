#!/usr/bin/env python3
"""Scrape Amazon product reviews for one ASIN and save them to a CSV.

Two ways to fetch pages:

* ``requests``: plain HTTP. Fast, but Amazon often answers with a captcha or
  a sign-in wall, so it may return nothing.
* ``selenium``: drives a real Chrome window and clicks through the pages.
  Slower, but this is what worked in practice.

``auto`` (the default) tries ``requests`` first and falls back to Selenium.

Reviewer names are not collected: the analysis does not need them, and it
keeps personal data out of the saved CSV.

Examples:
    python scrape_reviews.py --asin B07HRJ2VPK --pages 10 --method selenium
    python scrape_reviews.py --list-flavors --method selenium --login-wait 120

Amazon's page layout changes often, so the CSS selectors below may need
updating. Use ``--debug-html`` to save the raw HTML of any page that parsed
to zero reviews, then inspect it.

Amazon's Conditions of Use restrict automated access. Keep runs small and
slow, and use this for personal research only.
"""

from __future__ import annotations

import argparse
import logging
import random
import re
import sys
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urljoin, urlparse, urlunparse

import pandas as pd
import requests
from bs4 import BeautifulSoup

try:
    import lxml  # noqa: F401

    BS_PARSER = "lxml"
except ImportError:
    BS_PARSER = "html.parser"

log = logging.getLogger("scrape_reviews")

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0.0.0 Safari/537.36"
)
DEFAULT_HEADERS = {"User-Agent": USER_AGENT, "Accept-Language": "en-US,en;q=0.9"}
REQUEST_TIMEOUT = 20
PAUSE_RANGE = (1.5, 3.5)  # seconds to wait between pages

REVIEW_SELECTOR = 'div[data-hook="review"], div[id^="customer_review-"]'
ANTIBOT_MARKERS = (
    "captcha",
    "make sure you're not a robot",
    "enter the characters you see below",
    "to discuss automated access",
)


@dataclass
class Review:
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


COLUMNS = [f.name for f in fields(Review)]


# --------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------

def _text(el, sep: str = "") -> str:
    return el.get_text(sep, strip=True) if el else ""


def _parse_title(div) -> str:
    """Return the review title, skipping the "x out of 5 stars" span.

    The title link holds the star rating and the title, each in its own span.
    Taking the first span returns the rating, which is what the old notebook
    did: every title in the 2025 CSV is "N.0 out of 5 stars".
    """
    link = div.select_one('[data-hook="review-title"]')
    if not link:
        return ""
    for span in link.find_all("span", recursive=True):
        txt = span.get_text(strip=True)
        if txt and not re.search(r"out of 5 stars", txt) and not span.find("span"):
            return txt
    return ""


def _parse_rating(div) -> float | None:
    el = div.select_one(
        'i[data-hook="review-star-rating"] span, '
        'i[data-hook="cmps-review-star-rating"] span'
    )
    m = re.search(r"([\d.]+)\s+out of\s+5", _text(el))
    return float(m.group(1)) if m else None


def _parse_helpful_votes(div) -> int:
    txt = _text(div.select_one('span[data-hook="helpful-vote-statement"]')).lower()
    if not txt:
        return 0
    if txt.startswith("one"):
        return 1
    m = re.search(r"(\d[\d,]*)", txt)
    return int(m.group(1).replace(",", "")) if m else 0


def parse_reviews_from_html(html: str, asin: str, page: int) -> list[Review]:
    soup = BeautifulSoup(html, BS_PARSER)
    reviews = []
    for div in soup.select(REVIEW_SELECTOR):
        body_el = div.select_one('span[data-hook="review-body"] span') or div.select_one(
            'span[data-hook="review-body"]'
        )
        variant_el = div.select_one('[data-hook="format-strip"]')
        reviews.append(
            Review(
                asin=asin,
                page=page,
                review_id=div.get("id"),
                title=_parse_title(div),
                rating=_parse_rating(div),
                date_text=_text(div.select_one('span[data-hook="review-date"]')),
                body=_text(body_el, " "),
                verified_purchase="Verified Purchase"
                in _text(div.select_one('span[data-hook="avp-badge"]')),
                helpful_votes=_parse_helpful_votes(div),
                variant=_text(variant_el, " "),
            )
        )
    return reviews


def looks_blocked(html: str) -> bool:
    text = html.lower()
    return any(marker in text for marker in ANTIBOT_MARKERS)


# --------------------------------------------------------------------------
# URLs
# --------------------------------------------------------------------------

def with_query(url: str, **params) -> str:
    """Return ``url`` with the given query parameters added or replaced."""
    parsed = urlparse(url)
    query = {k: v[0] for k, v in parse_qs(parsed.query).items()}
    query.update({k: str(v) for k, v in params.items()})
    return urlunparse(parsed._replace(query=urlencode(query)))


def reviews_url(base: str, page: int) -> str:
    return with_query(base, reviewerType="all_reviews", sortBy="recent", pageNumber=page)


def discover_reviews_url(session: requests.Session, asin: str, domain: str) -> str:
    """Find the "See all reviews" link on the product page, or fall back."""
    fallback = f"https://www.amazon.{domain}/product-reviews/{asin}/"
    product_url = f"https://www.amazon.{domain}/dp/{asin}"
    try:
        resp = session.get(product_url, timeout=REQUEST_TIMEOUT)
    except requests.RequestException as exc:
        log.warning("Product page request failed (%s); using %s", exc, fallback)
        return fallback
    if resp.status_code != 200 or looks_blocked(resp.text):
        log.info("Product page unavailable (status %s); using %s", resp.status_code, fallback)
        return fallback

    soup = BeautifulSoup(resp.text, BS_PARSER)
    link = soup.select_one('a[data-hook="see-all-reviews-link-foot"]') or soup.select_one(
        f'a[href*="/product-reviews/{asin}"]'
    )
    return urljoin(product_url, link["href"]) if link else fallback


# --------------------------------------------------------------------------
# Fetchers
# --------------------------------------------------------------------------

def _save_debug_html(debug_dir: Path | None, page: int, html: str) -> None:
    if debug_dir is None:
        return
    debug_dir.mkdir(parents=True, exist_ok=True)
    path = debug_dir / f"debug_amazon_page_{page}.html"
    path.write_text(html, encoding="utf-8")
    log.info("Saved page HTML to %s", path)


def fetch_with_requests(
    asin: str, pages: int, domain: str, debug_dir: Path | None = None
) -> list[Review]:
    session = requests.Session()
    session.headers.update(DEFAULT_HEADERS)
    base = discover_reviews_url(session, asin, domain)
    session.headers["Referer"] = base

    results: list[Review] = []
    for page in range(1, pages + 1):
        try:
            resp = session.get(reviews_url(base, page), timeout=REQUEST_TIMEOUT)
        except requests.RequestException as exc:
            log.warning("[requests] page %d failed: %s", page, exc)
            break
        if resp.status_code != 200:
            log.warning("[requests] page %d: HTTP %d", page, resp.status_code)
            break
        if looks_blocked(resp.text):
            log.warning("[requests] page %d: captcha / anti-bot page", page)
            break

        page_reviews = parse_reviews_from_html(resp.text, asin, page)
        log.info("[requests] page %d: %d reviews", page, len(page_reviews))
        if not page_reviews:
            _save_debug_html(debug_dir, page, resp.text)
            break
        results.extend(page_reviews)
        time.sleep(random.uniform(*PAUSE_RANGE))
    return results


def create_driver(headless: bool):
    """Start Chrome. Selenium Manager (Selenium 4.6+) downloads the driver."""
    from selenium import webdriver

    opts = webdriver.ChromeOptions()
    if headless:
        opts.add_argument("--headless=new")
    opts.add_argument("--window-size=1200,1800")
    opts.add_argument(f"--user-agent={USER_AGENT}")
    opts.add_argument("--disable-blink-features=AutomationControlled")
    opts.add_experimental_option("excludeSwitches", ["enable-automation"])
    opts.add_experimental_option("useAutomationExtension", False)
    driver = webdriver.Chrome(options=opts)
    driver.implicitly_wait(2)
    return driver


def _dismiss_overlays(driver) -> None:
    """Click away cookie / location banners if they are present."""
    from selenium.webdriver.common.by import By

    for by, sel in [
        (By.ID, "sp-cc-accept"),
        (By.XPATH, "//input[@name='accept']"),
        (By.XPATH, "//button[normalize-space()='Accept Cookies']"),
        (By.XPATH, "//button[normalize-space()='Continue']"),
        (By.CSS_SELECTOR, "button[aria-label='Close']"),
    ]:
        try:
            elems = driver.find_elements(by, sel)
            if elems:
                elems[0].click()
        except Exception:  # banner vanished or not clickable: ignore
            pass


def _first_review_id(driver) -> str | None:
    from selenium.webdriver.common.by import By

    els = driver.find_elements(By.CSS_SELECTOR, REVIEW_SELECTOR)
    return els[0].get_attribute("id") if els else None


def fetch_with_selenium(
    asin: str,
    pages: int,
    domain: str,
    headless: bool = False,
    login_wait: int = 0,
    debug_dir: Path | None = None,
) -> list[Review]:
    from selenium.common.exceptions import TimeoutException
    from selenium.webdriver.common.by import By
    from selenium.webdriver.support import expected_conditions as EC
    from selenium.webdriver.support.ui import WebDriverWait

    ready = EC.any_of(
        EC.presence_of_element_located((By.CSS_SELECTOR, REVIEW_SELECTOR)),
        EC.presence_of_element_located((By.CSS_SELECTOR, "form[action*='captcha']")),
    )

    driver = create_driver(headless=headless)
    results: list[Review] = []
    seen: set[str] = set()
    try:
        driver.get(reviews_url(f"https://www.amazon.{domain}/product-reviews/{asin}/", 1))
        if login_wait:
            # Amazon now often asks you to sign in before showing reviews.
            # Sign in by hand in the Chrome window; credentials never touch
            # this script.
            log.info("Waiting up to %ds for reviews to appear (sign in if asked)...", login_wait)
            try:
                WebDriverWait(driver, login_wait).until(
                    EC.presence_of_element_located((By.CSS_SELECTOR, REVIEW_SELECTOR))
                )
            except TimeoutException:
                log.warning("No reviews appeared within %ds.", login_wait)

        for page in range(1, pages + 1):
            if page > 1:
                prev_first = _first_review_id(driver)
                next_links = driver.find_elements(By.CSS_SELECTOR, "li.a-last a")
                if not next_links:
                    log.info("[selenium] no 'Next' link; last page reached")
                    break
                driver.execute_script("arguments[0].click();", next_links[0])
                try:
                    WebDriverWait(driver, 20).until(
                        lambda d: (fid := _first_review_id(d)) and fid != prev_first
                    )
                except TimeoutException:
                    log.warning("[selenium] page %d never loaded", page)
                    break

            _dismiss_overlays(driver)
            try:
                WebDriverWait(driver, 25).until(ready)
            except TimeoutException:
                log.warning("[selenium] page %d: timed out waiting for reviews", page)

            html = driver.page_source
            if driver.find_elements(By.CSS_SELECTOR, "form[action*='captcha']"):
                log.warning("[selenium] captcha page; stopping")
                break

            page_reviews = parse_reviews_from_html(html, asin, page)
            new = [r for r in page_reviews if r.review_id and r.review_id not in seen]
            seen.update(r.review_id for r in new)
            log.info("[selenium] page %d: %d reviews, %d new", page, len(page_reviews), len(new))
            if not new:
                _save_debug_html(debug_dir, page, html)
                break
            results.extend(new)
            time.sleep(random.uniform(*PAUSE_RANGE))
    finally:
        driver.quit()
    return results


# --------------------------------------------------------------------------
# Flavor listing (--list-flavors)
# --------------------------------------------------------------------------

@dataclass
class Variant:
    asin: str
    flavor: str
    size: str = ""


def _balanced_json(text: str, start: int):
    """Decode the JSON object or array that begins at ``text[start]``."""
    import json

    obj, _ = json.JSONDecoder().raw_decode(text, start)
    return obj


def _json_after(text: str, key: str):
    """Return the JSON value that follows ``"key":`` in inline JS, or None."""
    m = re.search(r'"%s"\s*:\s*' % re.escape(key), text)
    if not m:
        return None
    try:
        return _balanced_json(text, m.end())
    except ValueError:
        return None


def parse_variants(html: str) -> list[Variant]:
    """Extract the product's variations (one per ASIN) from a /dp/ page.

    Amazon has served this data in several shapes over the years. Each
    strategy is tried in turn; the first that yields results wins.
    """
    # 1) Classic twister: {"ASIN": ["Classic Milk Tea", "25 Servings"], ...}
    values = _json_after(html, "dimensionValuesDisplayData")
    if isinstance(values, dict) and values:
        dims = _json_after(html, "dimensionsDisplay") or []
        dims = [str(d).lower() for d in dims] if isinstance(dims, list) else []
        f_idx = next((i for i, d in enumerate(dims) if "flavor" in d), 0)
        s_idx = next((i for i, d in enumerate(dims) if "size" in d), None)
        out = []
        for asin, vals in values.items():
            if not isinstance(vals, list) or not vals:
                continue
            flavor = vals[f_idx] if f_idx < len(vals) else vals[0]
            size = vals[s_idx] if s_idx is not None and s_idx < len(vals) else ""
            out.append(Variant(asin, str(flavor), str(size)))
        if out:
            return out

    # 2) Index form: asinVariationValues {"ASIN": {"flavor_name": "3", ...}}
    #    with variationValues {"flavor_name": ["A", "B", ...], ...}
    av = _json_after(html, "asinVariationValues")
    vv = _json_after(html, "variationValues")
    if isinstance(av, dict) and isinstance(vv, dict):
        out = []
        for asin, dims in av.items():
            if not isinstance(dims, dict):
                continue

            def lookup(key):
                names = vv.get(key) or []
                idx = dims.get(key)
                try:
                    return names[int(idx)]
                except (TypeError, ValueError, IndexError):
                    return ""

            flavor = lookup("flavor_name")
            if flavor:
                out.append(Variant(asin, flavor, lookup("size_name")))
        if out:
            return out

    # 3) Swatch markup: <li data-asin="..."> inside the flavor selector
    soup = BeautifulSoup(html, BS_PARSER)
    out = []
    for li in soup.select(
        "#variation_flavor_name li[data-asin], #inline-twister-row-flavor_name li[data-asin], "
        "#tp-inline-twister-dim-values-container li[data-asin]"
    ):
        asin = li.get("data-asin") or li.get("data-defaultasin")
        label = (
            _text(li.select_one(".swatch-title-text-display, .swatch-title-text"))
            or (li.select_one("img") or {}).get("alt", "")
            or re.sub(r"^Click to select\s*", "", li.get("title", ""))
        )
        if asin and label:
            out.append(Variant(asin, label.strip()))
    return out


def parse_product_rating(html: str) -> tuple[int | None, float | None]:
    """Total ratings and star average shown on a /dp/ page (all variants)."""
    soup = BeautifulSoup(html, BS_PARSER)
    count_txt = _text(soup.select_one("#acrCustomerReviewText"))
    avg_el = soup.select_one("#acrPopover")
    avg_txt = (avg_el.get("title", "") if avg_el else "") or _text(
        soup.select_one('[data-hook="rating-out-of-text"]')
    )
    m_count = re.search(r"([\d,]+)", count_txt)
    m_avg = re.search(r"([\d.]+)\s+out of\s+5", avg_txt)
    return (
        int(m_count.group(1).replace(",", "")) if m_count else None,
        float(m_avg.group(1)) if m_avg else None,
    )


def parse_review_counts(html: str) -> tuple[int | None, int | None]:
    """(total ratings, ratings with written reviews) from a reviews page.

    Handles "1,234 total ratings, 210 with reviews" and the older
    "Showing 1-10 of 210 reviews" banner.
    """
    soup = BeautifulSoup(html, BS_PARSER)
    txt = _text(
        soup.select_one('[data-hook="cr-filter-info-review-rating-count"]')
        or soup.select_one("#filter-info-section")
    ).lower()
    total = re.search(r"([\d,]+)\s+(?:total|global)\s+ratings?", txt)
    with_reviews = re.search(r"([\d,]+)\s+with reviews?", txt) or re.search(
        r"of\s+([\d,]+)\s+reviews?", txt
    )
    as_int = lambda m: int(m.group(1).replace(",", "")) if m else None
    return as_int(total), as_int(with_reviews)


def _on_signin_page(url: str, html: str) -> bool:
    return "/ap/signin" in url or 'id="ap_email"' in html


class PageLoader:
    """Fetch pages with requests, switching to Selenium once blocked."""

    def __init__(self, method: str, headless: bool, login_wait: int):
        self.method = method
        self.headless = headless
        self.login_wait = login_wait
        self.session = requests.Session()
        self.session.headers.update(DEFAULT_HEADERS)
        self.driver = None

    def _selenium(self, url: str) -> str:
        if self.driver is None:
            self.driver = create_driver(self.headless)
        self.driver.get(url)
        html = self.driver.page_source
        if self.login_wait and (_on_signin_page(self.driver.current_url, html) or looks_blocked(html)):
            log.info("Sign in or solve the check in the Chrome window (waiting up to %ds)...", self.login_wait)
            deadline = time.time() + self.login_wait
            while time.time() < deadline:
                time.sleep(2)
                html = self.driver.page_source
                if not (_on_signin_page(self.driver.current_url, html) or looks_blocked(html)):
                    # after sign-in Amazon may land elsewhere; reload the target
                    self.driver.get(url)
                    html = self.driver.page_source
                    break
        _dismiss_overlays(self.driver)
        return html

    def get(self, url: str) -> str | None:
        """Return the page HTML, or None if it is blocked or unavailable."""
        if self.method in ("auto", "requests") and self.driver is None:
            try:
                resp = self.session.get(url, timeout=REQUEST_TIMEOUT)
                if resp.status_code == 200 and not looks_blocked(resp.text):
                    return resp.text
                log.info("[requests] %s blocked (HTTP %s)", url, resp.status_code)
            except requests.RequestException as exc:
                log.info("[requests] %s failed: %s", url, exc)
            if self.method == "requests":
                return None
            log.info("Switching to Selenium.")
        html = self._selenium(url)
        return None if looks_blocked(html) else html

    def close(self):
        if self.driver is not None:
            self.driver.quit()


def list_flavors(
    asin: str,
    domain: str = "com",
    method: str = "auto",
    headless: bool = False,
    login_wait: int = 0,
    counts: bool = True,
    debug_dir: Path | None = None,
) -> tuple[pd.DataFrame, dict]:
    """List a product's flavors and, optionally, review counts per flavor.

    Per-flavor counts come from each variant's reviews page filtered to that
    exact variant (``formatType=current_format``), summed across sizes.
    Returns (per-variant DataFrame, product-level summary dict).
    """
    loader = PageLoader(method, headless, login_wait)
    try:
        html = loader.get(f"https://www.amazon.{domain}/dp/{asin}")
        if html is None:
            raise RuntimeError("Product page was blocked. Try --method selenium --login-wait 120.")
        _save_debug_html(debug_dir, 0, html)  # keep the product page for checking the parser
        variants = parse_variants(html)
        total, average = parse_product_rating(html)
        summary = {"asin": asin, "total_ratings": total, "average_stars": average}
        if not variants:
            log.warning("No flavor selector found; the product may have a single flavor.")
            variants = [Variant(asin, "(single variant)")]

        rows = []
        for i, v in enumerate(variants, 1):
            row = asdict(v) | {"ratings": None, "written_reviews": None}
            if counts:
                url = with_query(
                    f"https://www.amazon.{domain}/product-reviews/{v.asin}/",
                    formatType="current_format",
                    reviewerType="all_reviews",
                )
                page = loader.get(url)
                if page is None:
                    log.warning("Reviews page for %s blocked; counts left blank.", v.asin)
                else:
                    row["ratings"], row["written_reviews"] = parse_review_counts(page)
                    if row["ratings"] is None and row["written_reviews"] is None:
                        _save_debug_html(debug_dir, i, page)
                log.info("[%d/%d] %s %s: %s ratings, %s written",
                         i, len(variants), v.flavor, v.size, row["ratings"], row["written_reviews"])
                time.sleep(random.uniform(*PAUSE_RANGE))
            rows.append(row)
    finally:
        loader.close()
    return pd.DataFrame(rows), summary


def print_flavor_table(df: pd.DataFrame, summary: dict) -> None:
    print(f"\nProduct {summary['asin']}: {summary['total_ratings']} ratings, "
          f"{summary['average_stars']} stars average (all flavors combined)\n")
    by_flavor = (
        df.groupby("flavor", sort=False)
          .agg(asins=("asin", lambda s: ", ".join(s)),
               ratings=("ratings", lambda s: s.sum(min_count=1)),
               written_reviews=("written_reviews", lambda s: s.sum(min_count=1)))
          .sort_values("written_reviews", ascending=False, na_position="last")
    )
    with pd.option_context("display.max_colwidth", 60, "display.width", 140):
        print(by_flavor.to_string())
    print(f"\n{len(by_flavor)} flavors, {len(df)} variants (flavor x size)")
    if by_flavor["written_reviews"].notna().any():
        print(f"Written reviews across flavors: {int(by_flavor['written_reviews'].sum())}")


def scrape(
    asin: str,
    pages: int = 5,
    domain: str = "com",
    method: str = "auto",
    headless: bool = False,
    login_wait: int = 0,
    debug_dir: Path | None = None,
) -> pd.DataFrame:
    reviews: list[Review] = []
    if method in ("auto", "requests"):
        reviews = fetch_with_requests(asin, pages, domain, debug_dir)
        if not reviews and method == "auto":
            log.info("Nothing from requests; switching to Selenium.")
    if method == "selenium" or (method == "auto" and not reviews):
        reviews = fetch_with_selenium(asin, pages, domain, headless, login_wait, debug_dir)
    return pd.DataFrame([asdict(r) for r in reviews], columns=COLUMNS)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--asin", default="B07HRJ2VPK", help="product ASIN (default: Boba Protein)")
    p.add_argument("--pages", type=int, default=10, help="review pages to fetch (10 per page)")
    p.add_argument("--domain", default="com", help="Amazon domain suffix, e.g. com, co.uk")
    p.add_argument("--method", choices=["auto", "requests", "selenium"], default="auto")
    p.add_argument("--headless", action="store_true", help="run Chrome without a window")
    p.add_argument(
        "--login-wait",
        type=int,
        default=0,
        metavar="SECONDS",
        help="Selenium only: wait this long for you to sign in by hand",
    )
    p.add_argument("--out", type=Path, help="output CSV (default: data/amazon_reviews_<ASIN>.csv)")
    p.add_argument("--debug-html", type=Path, metavar="DIR", help="save HTML of empty pages here")
    p.add_argument(
        "--list-flavors",
        action="store_true",
        help="list the product's flavors and review counts instead of scraping reviews",
    )
    p.add_argument(
        "--no-counts",
        action="store_true",
        help="with --list-flavors: list flavors only, skip the per-flavor review pages",
    )
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(message)s",
    )

    if args.list_flavors:
        try:
            flavors, summary = list_flavors(
                args.asin, args.domain, args.method, args.headless, args.login_wait,
                counts=not args.no_counts, debug_dir=args.debug_html,
            )
        except RuntimeError as exc:
            log.error("%s", exc)
            return 1
        print_flavor_table(flavors, summary)
        out = args.out or Path("data") / f"flavors_{args.asin}.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        flavors.to_csv(out, index=False)
        log.info("Saved per-variant table to %s", out)
        return 0

    df = scrape(
        args.asin, args.pages, args.domain, args.method, args.headless, args.login_wait, args.debug_html
    )
    if df.empty:
        log.error("No reviews collected. Try --method selenium --login-wait 120, or --debug-html.")
        return 1

    out = args.out or Path("data") / f"amazon_reviews_{args.asin}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, encoding="utf-8")
    log.info("Saved %d reviews to %s", len(df), out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
