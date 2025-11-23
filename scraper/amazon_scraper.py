import requests
from bs4 import BeautifulSoup
import random
import time

headers = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"
}

def scrape_reviews(product_url, max_pages=2):
    reviews_collected = []

    # Convert product page to review page
    base_url = product_url.replace("/dp/", "/product-reviews/")

    for page in range(1, max_pages + 1):
        url = f"{base_url}?pageNumber={page}"
        print(f"Scraping: {url}")

        response = requests.get(url, headers=headers)
        soup = BeautifulSoup(response.text, "lxml")

        review_divs = soup.find_all("span", {"data-hook": "review-body"})

        for div in review_divs:
            text = div.get_text(strip=True)
            if text:
                reviews_collected.append(text)

        time.sleep(random.uniform(1, 2.5))  # avoid rate limiting

    return reviews_collected
