import requests
from bs4 import BeautifulSoup
import json
import os
import time

def scrape_article(entry: dict) -> dict | None:
    url = entry["url"]
    
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0.0.0 Safari/537.36"
        )
    }

    try:
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()
    except requests.RequestException as e:
        print(f"Failed to fetch {url}: {e}")
        return None

    soup = BeautifulSoup(response.text, "html.parser")

    # Remove junk — nav, footer, ads, scripts
    for tag in soup(["nav", "footer", "script", "style",
                     "aside", "form", "header"]):
        tag.decompose()

    # Extract main text — prefer <article>, <main>, or <body>
    main = (
        soup.find("article") or
        soup.find("main") or
        soup.find("body")
    )

    if not main:
        return None

    raw_text = main.get_text(separator="\n")

    # Basic cleaning
    lines = [line.strip() for line in raw_text.splitlines()]
    lines = [l for l in lines if len(l) > 40]  # drop short nav fragments
    cleaned_text = "\n".join(lines)

    return {
        "url": url,
        "source_name": entry["source_name"],
        "topic": entry["topic"],
        "text": cleaned_text
    }


def scrape_all(sources):
    save_dir = "data/raw"
    os.makedirs(save_dir, exist_ok=True)

    for i, entry in enumerate(sources):
        print(f"Scraping {i+1}/{len(sources)}: {entry['topic']}")
        result = scrape_article(entry)

        if result:
            filename = f"{entry['topic'].replace(' ', '_')}_{entry['source_name']}.json"
            filepath = os.path.join(save_dir, filename)
            with open(filepath, "w", encoding="utf-8") as f:
                json.dump(result, f, indent=2)
            print(f"  Saved → {filepath}")
        else:
            print(f"  Skipped (failed)")

        time.sleep(2)  # be polite — don't hammer servers