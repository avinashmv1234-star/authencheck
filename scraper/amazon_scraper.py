# scraper/amazon_scraper.py
import re
import time
import random
import logging
from typing import List, Optional
from urllib.parse import urlparse, urljoin

import requests
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter, Retry

logger = logging.getLogger("amazon_scraper")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

# A common browser user-agent — rotate if you add more variants
DEFAULT_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                  "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept-Language": "en-US,en;q=0.9",
}

def _make_session(retries: int = 3, backoff: float = 0.3, headers: dict = None) -> requests.Session:
    session = requests.Session()
    hdrs = DEFAULT_HEADERS.copy()
    if headers:
        hdrs.update(headers)
    session.headers.update(hdrs)

    retry_strategy = Retry(
        total=retries,
        backoff_factor=backoff,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET", "POST"]
    )
    adapter = HTTPAdapter(max_retries=retry_strategy)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session

def _extract_jsonld_reviews(soup: BeautifulSoup) -> List[str]:
    """
    Attempt to parse JSON-LD script blocks and extract reviewBody fields.
    """
    texts = []
    for tag in soup.find_all("script", type="application/ld+json"):
        try:
            import json
            payload = json.loads(tag.string or "{}")
            # JSON-LD may be a dict or list
            candidates = [payload] if isinstance(payload, dict) else payload
            for cand in candidates:
                # Reviews might be in cand["review"] or cand.get("review", [])
                reviews = cand.get("review") or cand.get("reviews") or []
                if isinstance(reviews, dict):
                    reviews = [reviews]
                for r in reviews:
                    text = r.get("reviewBody") or r.get("description") or r.get("review")
                    if text:
                        texts.append(text.strip())
        except Exception:
            continue
    return texts

def _clean_text(s: str) -> str:
    # minimal cleaning; extend as needed
    return " ".join(s.split()).strip()

def _product_url_to_review_base(url: str) -> Optional[str]:
    """
    Convert a product URL to its review-listing base URL.
    Handles common formats like:
      - https://www.amazon.in/dp/ASIN
      - https://www.amazon.in/gp/product/ASIN
      - https://www.amazon.in/Some-Name/dp/ASIN/
    Returns None if transformation is impossible.
    """
    try:
        parsed = urlparse(url)
        base = f"{parsed.scheme}://{parsed.netloc}"
        # try to find ASIN
        m = re.search(r"/dp/([A-Z0-9]{10})", parsed.path)
        if not m:
            m = re.search(r"/gp/product/([A-Z0-9]{10})", parsed.path)
        if m:
            asin = m.group(1)
            # Amazon review pages often use: /product-reviews/ASIN/?pageNumber=X
            return urljoin(base, f"/product-reviews/{asin}/")
        # if url already looks like a product-reviews page
        if "product-reviews" in parsed.path:
            return url
        # fallback: if path contains /reviews/ or /product-reviews/
        return url
    except Exception:
        return None

def scrape_reviews(product_url: str, max_pages: int = 2, delay_range: tuple = (1.0, 2.5),
                   headers: dict = None, timeout: float = 10.0) -> List[str]:
    """
    Scrape review texts from an Amazon product page.

    :param product_url: full product URL or review page URL
    :param max_pages: how many review pages to fetch (small by default)
    :param delay_range: randomized sleep between requests (min, max)
    :param headers: optional headers to merge with default
    :param timeout: request timeout in seconds
    :return: list of review text strings (may be empty)
    """
    session = _make_session(headers=headers)
    base_review_url = _product_url_to_review_base(product_url)
    if not base_review_url:
        logger.warning("Could not convert product URL to reviews URL: %s", product_url)
        return []

    reviews_collected: List[str] = []

    for page in range(1, max_pages + 1):
        page_url = f"{base_review_url}?pageNumber={page}"
        logger.info("Scraping page: %s", page_url)
        try:
            resp = session.get(page_url, timeout=timeout)
            if resp.status_code == 404:
                logger.warning("Page not found (404): %s", page_url)
                break
            if resp.status_code == 503:
                logger.warning("Received 503 (possible block/CAPTCHA) for: %s", page_url)
                break

            soup = BeautifulSoup(resp.text, "lxml")

            # Strategy 1: try JSON-LD structured reviews (more stable if present)
            jsonld_texts = _extract_jsonld_reviews(soup)
            if jsonld_texts:
                for t in jsonld_texts:
                    t = _clean_text(t)
                    if t:
                        reviews_collected.append(t)
                # continue to next page
                time.sleep(random.uniform(*delay_range))
                continue

            # Strategy 2: DOM parsing fallback - common selectors for Amazon review bodies
            texts_page = []
            # common Amazon desktop selectors (approx)
            selectors = [
                ("span", {"data-hook": "review-body"}),  # newer layout
                ("div", {"data-hook": "review-collapsed"}), 
                ("span", {"class": "a-size-base review-text review-text-content"}),
                ("span", {"class": "a-size-base review-text"}),
                ("div", {"class": "reviewText"})
            ]
            for tag_name, attrs in selectors:
                for node in soup.find_all(tag_name, attrs=attrs):
                    txt = node.get_text(separator=" ", strip=True)
                    if txt:
                        texts_page.append(txt)

            # Additional fallback: look for attributes that contain 'review' in data-hook/class
            if not texts_page:
                for node in soup.find_all(True):
                    # cheap heuristic: element with 'review' in class or data-hook
                    cls = " ".join(node.get("class", []))
                    dh = node.get("data-hook", "") or node.get("data-reviewid", "")
                    if "review" in cls.lower() or "review" in str(dh).lower():
                        txt = node.get_text(separator=" ", strip=True)
                        if txt and len(txt) > 30:  # avoid tiny snippets
                            texts_page.append(txt)

            # Deduplicate & clean
            for t in texts_page:
                cleaned = _clean_text(t)
                if cleaned and cleaned not in reviews_collected:
                    reviews_collected.append(cleaned)

            # polite delay
            time.sleep(random.uniform(*delay_range))

        except requests.RequestException as e:
            logger.exception("Request failed for %s: %s", page_url, e)
            # briefly backoff and continue or break depending on error
            time.sleep(2.0)
            continue
        except Exception as e:
            logger.exception("Unexpected error while scraping %s: %s", page_url, e)
            break

    logger.info("Collected %d reviews (requested %d pages)", len(reviews_collected), max_pages)
    return reviews_collected
