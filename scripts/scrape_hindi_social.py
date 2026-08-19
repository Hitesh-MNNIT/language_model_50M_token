#!/usr/bin/env python3
"""
Hindi Social Media & Discussion Scraper
Sources: Reddit, Quora Hindi, Hindi News Archives, Hindi Blogs/Forums
Target: 500MB+ total manual data (currently at ~387MB, need ~120MB more)
"""

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'pylibs'))

import os
import re
import time
import hashlib
import unicodedata
from urllib.parse import urljoin, urlparse, quote_plus
from collections import deque

import requests
from bs4 import BeautifulSoup
from tqdm import tqdm

# Constants
OUTPUT_DIR = str(Path(__file__).resolve().parents[2] / 'lma-project' / 'hindi' / 'data' / 'manual')
HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "hi,en;q=0.5",
    "Accept-Encoding": "gzip, deflate",
}
MIN_DOC_LENGTH = 100
DEVANAGARI_THRESHOLD = 0.40
DELAY = 2.0  # seconds between requests (respectful)

seen_hashes = set()
session = requests.Session()
session.headers.update(HEADERS)
session.verify = False

# Suppress SSL warnings
import urllib3
from pathlib import Path
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)


def is_hindi(text):
    """Check if text is predominantly Hindi Devanagari (>40% Devanagari chars)."""
    if not text or len(text) < MIN_DOC_LENGTH:
        return False
    dev_count = sum(1 for ch in text if 'ऀ' <= ch <= 'ॿ')
    alpha_count = sum(1 for ch in text if unicodedata.category(ch).startswith('L'))
    if alpha_count == 0:
        return False
    return (dev_count / alpha_count) >= DEVANAGARI_THRESHOLD


def clean_text(text):
    """Normalize and clean text."""
    text = unicodedata.normalize('NFC', text)
    # Remove URLs
    text = re.sub(r'https?://\S+', '', text)
    # Remove excessive whitespace
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r'\n ', '\n', text)
    return text.strip()


def is_new(text):
    """Check if text is not a duplicate using MD5 hash."""
    normalized = re.sub(r'\s+', ' ', text.strip())
    h = hashlib.md5(normalized.encode()).hexdigest()
    if h in seen_hashes:
        return False
    seen_hashes.add(h)
    return True


def fetch(url, timeout=30):
    """Fetch URL with error handling."""
    try:
        r = session.get(url, timeout=timeout)
        if r.status_code == 200:
            return r
        if r.status_code == 429:
            print(f"  Rate limited, sleeping 10s...")
            time.sleep(10)
        elif r.status_code == 403:
            print(f"  403 Forbidden: {url[:80]}")
    except requests.exceptions.Timeout:
        print(f"  Timeout: {url[:80]}")
    except requests.exceptions.ConnectionError:
        print(f"  Connection error: {url[:80]}")
    except Exception as e:
        print(f"  Error fetching {url[:60]}: {e}")
    return None


def save_text(filepath, text):
    """Append text to file."""
    with open(filepath, 'a', encoding='utf-8') as f:
        f.write(text + '\n\n')


def get_file_size_mb(filepath):
    """Get file size in MB."""
    if os.path.exists(filepath):
        return os.path.getsize(filepath) / (1024 * 1024)
    return 0.0


# =============================================================================
# SOURCE 1: Reddit Hindi Subreddits (old.reddit.com)
# =============================================================================

def scrape_reddit():
    """Scrape Hindi content from Reddit using old.reddit.com (no API needed)."""
    output_file = os.path.join(OUTPUT_DIR, "manual_hindi_reddit.txt")
    print("\n" + "="*60)
    print("SOURCE: Reddit Hindi Subreddits")
    print("="*60)

    subreddits = [
        'hindi', 'india', 'bollywood', 'UPSC', 'IndiaSpeaks',
        'IndianStockMarket', 'Chodi', 'IndianDankMemes',
        'developersIndia', 'IndianGaming', 'IndianFood',
        'IndianStreetFood', 'indiasocial', 'Cricket',
        'IndianTeenagers', 'IndianBooks'
    ]

    sort_types = ['top', 'hot', 'new']
    time_filters = ['all', 'year', 'month']

    total_docs = 0
    total_chars = 0
    pages_fetched = 0

    for subreddit in subreddits:
        print(f"\n  Scraping r/{subreddit}...")
        sub_docs = 0

        for sort_type in sort_types:
            for time_filter in time_filters:
                if sort_type != 'top' and time_filter != 'all':
                    continue  # time filter only applies to 'top'

                after = None
                consecutive_fails = 0

                for page in range(50):  # Up to 50 pages per sort
                    if consecutive_fails >= 3:
                        break

                    url = f"https://old.reddit.com/r/{subreddit}/{sort_type}/"
                    params = f"?t={time_filter}" if sort_type == 'top' else ""
                    if after:
                        params += f"&after={after}" if params else f"?after={after}"
                    url += params

                    resp = fetch(url)
                    pages_fetched += 1

                    if not resp:
                        consecutive_fails += 1
                        time.sleep(DELAY)
                        continue

                    consecutive_fails = 0
                    soup = BeautifulSoup(resp.text, 'lxml')

                    # Extract posts
                    posts = soup.find_all('div', class_=re.compile(r'thing'))
                    if not posts:
                        break

                    for post in posts:
                        text_parts = []

                        # Post title
                        title_elem = post.find('a', class_='title')
                        if title_elem:
                            text_parts.append(title_elem.get_text(strip=True))

                        # Self text (for text posts)
                        selftext = post.find('div', class_='md')
                        if selftext:
                            text_parts.append(selftext.get_text(separator='\n', strip=True))

                        text = '\n'.join(text_parts)
                        text = clean_text(text)

                        if is_hindi(text) and is_new(text):
                            save_text(output_file, text)
                            total_docs += 1
                            sub_docs += 1
                            total_chars += len(text)

                    # Get 'after' token for pagination
                    next_btn = soup.find('span', class_='next-button')
                    if next_btn:
                        next_link = next_btn.find('a')
                        if next_link and 'after=' in next_link.get('href', ''):
                            after = next_link['href'].split('after=')[1].split('&')[0]
                        else:
                            break
                    else:
                        break

                    if pages_fetched % 50 == 0:
                        size = get_file_size_mb(output_file)
                        print(f"    Pages: {pages_fetched}, Docs: {total_docs}, File: {size:.1f} MB")

                    time.sleep(DELAY)

        print(f"    r/{subreddit}: {sub_docs} Hindi documents")

    # Also try to get comments from individual posts
    print("\n  Fetching comments from top posts...")
    scrape_reddit_comments(output_file)

    size = get_file_size_mb(output_file)
    print(f"\n  Reddit TOTAL: {total_docs} docs, {size:.1f} MB")
    return total_docs


def scrape_reddit_comments(output_file):
    """Fetch comments from top Reddit posts in Hindi subreddits."""
    subreddits = ['hindi', 'india', 'UPSC', 'IndiaSpeaks', 'bollywood']
    docs_added = 0

    for subreddit in subreddits:
        # Get top posts listing
        url = f"https://old.reddit.com/r/{subreddit}/top/?t=all"
        resp = fetch(url)
        if not resp:
            continue

        soup = BeautifulSoup(resp.text, 'lxml')
        # Find post links
        post_links = []
        for link in soup.find_all('a', class_='title', href=True):
            href = link['href']
            if '/comments/' in href:
                if not href.startswith('http'):
                    href = 'https://old.reddit.com' + href
                post_links.append(href)

        for post_url in post_links[:30]:  # Top 30 posts per subreddit
            resp = fetch(post_url)
            if not resp:
                time.sleep(DELAY)
                continue

            soup = BeautifulSoup(resp.text, 'lxml')
            comments = soup.find_all('div', class_='md')

            comment_texts = []
            for comment in comments:
                ct = comment.get_text(separator='\n', strip=True)
                ct = clean_text(ct)
                if len(ct) > 50:
                    comment_texts.append(ct)

            # Combine all Hindi comments from this post
            all_text = '\n\n'.join(comment_texts)
            if is_hindi(all_text) and is_new(all_text):
                save_text(output_file, all_text)
                docs_added += 1

            time.sleep(DELAY)

    print(f"    Comments: {docs_added} comment threads added")


# =============================================================================
# SOURCE 2: Quora Hindi (hi.quora.com)
# =============================================================================

def scrape_quora_hindi():
    """Scrape Hindi Q&A from hi.quora.com."""
    output_file = os.path.join(OUTPUT_DIR, "manual_hindi_quora.txt")
    print("\n" + "="*60)
    print("SOURCE: Quora Hindi (hi.quora.com)")
    print("="*60)

    # Hindi Quora topic pages
    topics = [
        'भारतीय-राजनीति', 'हिंदी-भाषा', 'भारतीय-इतिहास',
        'बॉलीवुड', 'शिक्षा', 'विज्ञान', 'प्रौद्योगिकी',
        'स्वास्थ्य', 'रिश्ते', 'दर्शन', 'धर्म',
        'भारतीय-संस्कृति', 'हिंदी-साहित्य', 'कविता',
        'योग', 'आयुर्वेद', 'व्यवसाय', 'करियर',
        'मनोविज्ञान', 'पर्यावरण', 'खेल-कूद'
    ]

    total_docs = 0
    pages_fetched = 0

    for topic in topics:
        url = f"https://hi.quora.com/topic/{quote_plus(topic)}"
        resp = fetch(url)
        pages_fetched += 1

        if not resp:
            time.sleep(DELAY)
            continue

        soup = BeautifulSoup(resp.text, 'lxml')

        # Extract Q&A content
        # Quora uses various div classes for answers
        answer_divs = soup.find_all(['div', 'span'], class_=re.compile(r'(answer|q-text|content)'))

        for div in answer_divs:
            text = div.get_text(separator='\n', strip=True)
            text = clean_text(text)

            if is_hindi(text) and is_new(text):
                save_text(output_file, text)
                total_docs += 1

        # Find question links on topic page
        q_links = []
        for a in soup.find_all('a', href=True):
            href = a['href']
            if '/answer/' in href or 'hi.quora.com/' in href:
                if not href.startswith('http'):
                    href = 'https://hi.quora.com' + href
                q_links.append(href)

        # Visit individual question pages
        for q_url in q_links[:20]:
            resp = fetch(q_url)
            pages_fetched += 1
            if not resp:
                time.sleep(DELAY)
                continue

            soup = BeautifulSoup(resp.text, 'lxml')

            # Get all text content
            for div in soup.find_all(['div', 'span'], class_=re.compile(r'(answer|q-text|content)')):
                text = div.get_text(separator='\n', strip=True)
                text = clean_text(text)
                if is_hindi(text) and is_new(text):
                    save_text(output_file, text)
                    total_docs += 1

            if pages_fetched % 50 == 0:
                size = get_file_size_mb(output_file)
                print(f"    Pages: {pages_fetched}, Docs: {total_docs}, File: {size:.1f} MB")

            time.sleep(DELAY)

        time.sleep(DELAY)

    size = get_file_size_mb(output_file)
    print(f"\n  Quora Hindi TOTAL: {total_docs} docs, {size:.1f} MB")
    return total_docs


# =============================================================================
# SOURCE 3: Hindi News Archives (Amar Ujala, NBT, Dainik Jagran)
# =============================================================================

def scrape_hindi_news():
    """Scrape Hindi news articles from major Hindi news sites."""
    output_file = os.path.join(OUTPUT_DIR, "manual_hindi_news_articles.txt")
    print("\n" + "="*60)
    print("SOURCE: Hindi News Sites (Amar Ujala, NBT, Dainik Jagran)")
    print("="*60)

    total_docs = 0

    # --- Amar Ujala ---
    print("\n  [1/4] Amar Ujala...")
    docs = scrape_amar_ujala(output_file)
    total_docs += docs

    # --- Navbharat Times ---
    print("\n  [2/4] Navbharat Times...")
    docs = scrape_nbt(output_file)
    total_docs += docs

    # --- Dainik Jagran ---
    print("\n  [3/4] Dainik Jagran...")
    docs = scrape_jagran(output_file)
    total_docs += docs

    # --- Hindustan (Live Hindustan) ---
    print("\n  [4/4] Live Hindustan...")
    docs = scrape_livehindustan(output_file)
    total_docs += docs

    size = get_file_size_mb(output_file)
    print(f"\n  News TOTAL: {total_docs} docs, {size:.1f} MB")
    return total_docs


def scrape_amar_ujala(output_file):
    """Scrape articles from amarujala.com."""
    docs = 0
    pages_fetched = 0

    # Amar Ujala has section pages with article listings
    sections = [
        'india-news', 'entertainment', 'sports', 'business',
        'lifestyle', 'education', 'technology', 'religion',
        'astrology', 'health', 'career', 'crime',
        'uttar-pradesh', 'delhi', 'madhya-pradesh', 'rajasthan',
        'bihar', 'jharkhand', 'uttarakhand', 'chhattisgarh',
    ]

    for section in sections:
        # Try multiple pages per section
        for page_num in range(1, 51):  # 50 pages per section
            url = f"https://www.amarujala.com/{section}?page={page_num}"
            resp = fetch(url)
            pages_fetched += 1

            if not resp:
                if pages_fetched > 5:
                    break  # Section likely exhausted
                time.sleep(DELAY)
                continue

            soup = BeautifulSoup(resp.text, 'lxml')

            # Find article links
            article_links = set()
            for a in soup.find_all('a', href=True):
                href = a['href']
                if '/story/' in href or '/news/' in href:
                    if not href.startswith('http'):
                        href = 'https://www.amarujala.com' + href
                    article_links.add(href)

            if not article_links:
                break

            # Visit each article
            for article_url in list(article_links)[:15]:
                resp2 = fetch(article_url)
                pages_fetched += 1
                if not resp2:
                    time.sleep(DELAY)
                    continue

                soup2 = BeautifulSoup(resp2.text, 'lxml')

                # Extract article body
                article_body = soup2.find('div', class_=re.compile(r'(article|story|content|body)'))
                if not article_body:
                    article_body = soup2.find('article')
                if not article_body:
                    # Fallback: get all paragraphs
                    paragraphs = soup2.find_all('p')
                    text = '\n'.join(p.get_text(strip=True) for p in paragraphs)
                else:
                    text = article_body.get_text(separator='\n', strip=True)

                text = clean_text(text)
                if is_hindi(text) and is_new(text):
                    save_text(output_file, text)
                    docs += 1

                time.sleep(DELAY)

            if pages_fetched % 50 == 0:
                size = get_file_size_mb(output_file)
                print(f"    Amar Ujala: pages={pages_fetched}, docs={docs}, {size:.1f} MB")

            time.sleep(DELAY)

    print(f"    Amar Ujala: {docs} articles")
    return docs


def scrape_nbt(output_file):
    """Scrape articles from navbharattimes.indiatimes.com."""
    docs = 0
    pages_fetched = 0

    sections = [
        'india', 'business', 'sports', 'entertainment',
        'lifestyle', 'education', 'technology', 'astrology',
        'delhi', 'lucknow', 'patna', 'mumbai',
        'movie-reviews', 'cricket', 'career'
    ]

    for section in sections:
        for page_num in range(1, 31):
            url = f"https://navbharattimes.indiatimes.com/{section}/articlelist/{page_num}.cms"
            resp = fetch(url)
            pages_fetched += 1

            if not resp:
                break

            soup = BeautifulSoup(resp.text, 'lxml')

            # Find article links
            article_links = set()
            for a in soup.find_all('a', href=True):
                href = a['href']
                if '/articleshow/' in href or '/news/' in href:
                    if not href.startswith('http'):
                        href = 'https://navbharattimes.indiatimes.com' + href
                    article_links.add(href)

            if not article_links:
                break

            for article_url in list(article_links)[:10]:
                resp2 = fetch(article_url)
                pages_fetched += 1
                if not resp2:
                    time.sleep(DELAY)
                    continue

                soup2 = BeautifulSoup(resp2.text, 'lxml')

                # NBT article content
                article_div = soup2.find('div', class_=re.compile(r'(article|content|story|_3YYSt)'))
                if not article_div:
                    article_div = soup2.find('article')
                if not article_div:
                    paragraphs = soup2.find_all('p')
                    text = '\n'.join(p.get_text(strip=True) for p in paragraphs)
                else:
                    text = article_div.get_text(separator='\n', strip=True)

                text = clean_text(text)
                if is_hindi(text) and is_new(text):
                    save_text(output_file, text)
                    docs += 1

                time.sleep(DELAY)

            if pages_fetched % 50 == 0:
                size = get_file_size_mb(output_file)
                print(f"    NBT: pages={pages_fetched}, docs={docs}, {size:.1f} MB")

            time.sleep(DELAY)

    print(f"    NBT: {docs} articles")
    return docs


def scrape_jagran(output_file):
    """Scrape articles from jagran.com."""
    docs = 0
    pages_fetched = 0

    sections = [
        'national', 'entertainment', 'sports', 'business',
        'lifestyle', 'education', 'technology', 'religion',
        'astrology', 'world', 'cricket', 'bollywood',
        'politics', 'health', 'career'
    ]

    for section in sections:
        for page_num in range(1, 31):
            url = f"https://www.jagran.com/{section}/page-{page_num}"
            resp = fetch(url)
            pages_fetched += 1

            if not resp:
                break

            soup = BeautifulSoup(resp.text, 'lxml')

            article_links = set()
            for a in soup.find_all('a', href=True):
                href = a['href']
                if '-news-' in href or '/article/' in href:
                    if not href.startswith('http'):
                        href = 'https://www.jagran.com' + href
                    article_links.add(href)

            if not article_links:
                break

            for article_url in list(article_links)[:10]:
                resp2 = fetch(article_url)
                pages_fetched += 1
                if not resp2:
                    time.sleep(DELAY)
                    continue

                soup2 = BeautifulSoup(resp2.text, 'lxml')

                article_div = soup2.find('div', class_=re.compile(r'(article|content|story|ArticleBody)'))
                if not article_div:
                    article_div = soup2.find('article')
                if not article_div:
                    paragraphs = soup2.find_all('p')
                    text = '\n'.join(p.get_text(strip=True) for p in paragraphs)
                else:
                    text = article_div.get_text(separator='\n', strip=True)

                text = clean_text(text)
                if is_hindi(text) and is_new(text):
                    save_text(output_file, text)
                    docs += 1

                time.sleep(DELAY)

            if pages_fetched % 50 == 0:
                size = get_file_size_mb(output_file)
                print(f"    Jagran: pages={pages_fetched}, docs={docs}, {size:.1f} MB")

            time.sleep(DELAY)

    print(f"    Jagran: {docs} articles")
    return docs


def scrape_livehindustan(output_file):
    """Scrape articles from livehindustan.com."""
    docs = 0
    pages_fetched = 0

    sections = [
        'national', 'entertainment', 'sports', 'business',
        'lifestyle', 'career', 'astrology', 'gadgets',
        'ncr', 'bihar', 'up', 'jharkhand', 'mp',
    ]

    for section in sections:
        for page_num in range(1, 31):
            url = f"https://www.livehindustan.com/{section}/page-{page_num}"
            resp = fetch(url)
            pages_fetched += 1

            if not resp:
                break

            soup = BeautifulSoup(resp.text, 'lxml')

            article_links = set()
            for a in soup.find_all('a', href=True):
                href = a['href']
                if '/news/' in href or '/story/' in href:
                    if not href.startswith('http'):
                        href = 'https://www.livehindustan.com' + href
                    article_links.add(href)

            if not article_links:
                break

            for article_url in list(article_links)[:10]:
                resp2 = fetch(article_url)
                pages_fetched += 1
                if not resp2:
                    time.sleep(DELAY)
                    continue

                soup2 = BeautifulSoup(resp2.text, 'lxml')

                article_div = soup2.find('div', class_=re.compile(r'(article|content|story|detail)'))
                if not article_div:
                    article_div = soup2.find('article')
                if not article_div:
                    paragraphs = soup2.find_all('p')
                    text = '\n'.join(p.get_text(strip=True) for p in paragraphs)
                else:
                    text = article_div.get_text(separator='\n', strip=True)

                text = clean_text(text)
                if is_hindi(text) and is_new(text):
                    save_text(output_file, text)
                    docs += 1

                time.sleep(DELAY)

            if pages_fetched % 50 == 0:
                size = get_file_size_mb(output_file)
                print(f"    LiveHindustan: pages={pages_fetched}, docs={docs}, {size:.1f} MB")

            time.sleep(DELAY)

    print(f"    Live Hindustan: {docs} articles")
    return docs


# =============================================================================
# SOURCE 4: Hindi Blogs and Content Sites
# =============================================================================

def scrape_hindi_blogs():
    """Scrape Hindi blogs and content from various sources."""
    output_file = os.path.join(OUTPUT_DIR, "manual_hindi_blogs.txt")
    print("\n" + "="*60)
    print("SOURCE: Hindi Blogs & Content Sites")
    print("="*60)

    total_docs = 0

    # --- Hindi Webdunia ---
    print("\n  [1/4] Hindi Webdunia...")
    docs = scrape_webdunia(output_file)
    total_docs += docs

    # --- HindiKunj ---
    print("\n  [2/4] HindiKunj...")
    docs = scrape_hindikunj(output_file)
    total_docs += docs

    # --- Hindi Blogs (various) ---
    print("\n  [3/4] Hindi Blog Sites...")
    docs = scrape_hindi_blog_sites(output_file)
    total_docs += docs

    # --- Hindi Wikipedia Simple articles ---
    print("\n  [4/4] Hindi Sahitya Sites...")
    docs = scrape_hindi_sahitya(output_file)
    total_docs += docs

    size = get_file_size_mb(output_file)
    print(f"\n  Blogs TOTAL: {total_docs} docs, {size:.1f} MB")
    return total_docs


def scrape_webdunia(output_file):
    """Scrape content from hindi.webdunia.com."""
    docs = 0
    pages_fetched = 0

    sections = [
        'religion', 'entertainment', 'sports', 'education',
        'health-fitness', 'astrology', 'literature', 'food',
        'beauty', 'lifestyle', 'technology', 'travel',
        'news-national', 'news-international', 'article'
    ]

    for section in sections:
        for page_num in range(1, 31):
            url = f"https://hindi.webdunia.com/{section}?page={page_num}"
            resp = fetch(url)
            pages_fetched += 1

            if not resp:
                break

            soup = BeautifulSoup(resp.text, 'lxml')

            article_links = set()
            for a in soup.find_all('a', href=True):
                href = a['href']
                if '/article/' in href or '/news/' in href or '/story/' in href:
                    if not href.startswith('http'):
                        href = 'https://hindi.webdunia.com' + href
                    article_links.add(href)

            if not article_links:
                break

            for article_url in list(article_links)[:10]:
                resp2 = fetch(article_url)
                pages_fetched += 1
                if not resp2:
                    time.sleep(DELAY)
                    continue

                soup2 = BeautifulSoup(resp2.text, 'lxml')

                article_div = soup2.find('div', class_=re.compile(r'(article|content|story|body)'))
                if not article_div:
                    paragraphs = soup2.find_all('p')
                    text = '\n'.join(p.get_text(strip=True) for p in paragraphs)
                else:
                    text = article_div.get_text(separator='\n', strip=True)

                text = clean_text(text)
                if is_hindi(text) and is_new(text):
                    save_text(output_file, text)
                    docs += 1

                time.sleep(DELAY)

            if pages_fetched % 50 == 0:
                size = get_file_size_mb(output_file)
                print(f"    Webdunia: pages={pages_fetched}, docs={docs}, {size:.1f} MB")

            time.sleep(DELAY)

    print(f"    Webdunia: {docs} articles")
    return docs


def scrape_hindikunj(output_file):
    """Scrape content from hindikunj.com."""
    docs = 0
    pages_fetched = 0

    # HindiKunj has essays, stories, poems
    categories = [
        'hindi-essays', 'hindi-stories', 'hindi-poems',
        'biography', 'hindi-grammar', 'moral-stories',
        'festivals', 'slogans', 'quotes',
        'letter-writing', 'speech', 'paragraph',
    ]

    for category in categories:
        url = f"https://www.hindikunj.com/category/{category}"
        resp = fetch(url)
        pages_fetched += 1

        if not resp:
            time.sleep(DELAY)
            continue

        soup = BeautifulSoup(resp.text, 'lxml')

        # Find article links
        article_links = set()
        for a in soup.find_all('a', href=True):
            href = a['href']
            if 'hindikunj.com' in href and '/category/' not in href and href.endswith('.html'):
                article_links.add(href)

        for article_url in list(article_links)[:20]:
            resp2 = fetch(article_url)
            pages_fetched += 1
            if not resp2:
                time.sleep(DELAY)
                continue

            soup2 = BeautifulSoup(resp2.text, 'lxml')

            # Get main content
            content_div = soup2.find('div', class_=re.compile(r'(entry|post|content|article)'))
            if not content_div:
                paragraphs = soup2.find_all('p')
                text = '\n'.join(p.get_text(strip=True) for p in paragraphs)
            else:
                text = content_div.get_text(separator='\n', strip=True)

            text = clean_text(text)
            if is_hindi(text) and is_new(text):
                save_text(output_file, text)
                docs += 1

            time.sleep(DELAY)

        if pages_fetched % 50 == 0:
            print(f"    HindiKunj: pages={pages_fetched}, docs={docs}")
        time.sleep(DELAY)

    print(f"    HindiKunj: {docs} articles")
    return docs


def scrape_hindi_blog_sites(output_file):
    """Scrape from various Hindi blog/content sites."""
    docs = 0
    pages_fetched = 0

    # List of Hindi content sites with their patterns
    sites = [
        {
            'name': 'HindiVidya',
            'base': 'https://www.hindividya.com',
            'listing_urls': [
                'https://www.hindividya.com/category/essay/',
                'https://www.hindividya.com/category/biography/',
                'https://www.hindividya.com/category/story/',
                'https://www.hindividya.com/category/poem/',
                'https://www.hindividya.com/category/health/',
            ]
        },
        {
            'name': 'MyHindiGK',
            'base': 'https://www.myhindigk.com',
            'listing_urls': [
                'https://www.myhindigk.com/category/gk/',
                'https://www.myhindigk.com/category/essay/',
                'https://www.myhindigk.com/category/biography/',
            ]
        },
        {
            'name': 'AchhiKhabar',
            'base': 'https://www.achhikhabar.com',
            'listing_urls': [
                'https://www.achhikhabar.com/category/motivational-stories-in-hindi/',
                'https://www.achhikhabar.com/category/hindi-quotes/',
                'https://www.achhikhabar.com/category/inspirational-hindi/',
            ]
        },
        {
            'name': 'HindiSoch',
            'base': 'https://www.hindisoch.com',
            'listing_urls': [
                'https://www.hindisoch.com/category/motivational-story/',
                'https://www.hindisoch.com/category/essay/',
                'https://www.hindisoch.com/category/biography/',
            ]
        },
    ]

    for site in sites:
        site_docs = 0
        for listing_url in site['listing_urls']:
            # Try multiple pages
            for page_num in range(1, 11):
                if page_num == 1:
                    url = listing_url
                else:
                    url = f"{listing_url}page/{page_num}/"

                resp = fetch(url)
                pages_fetched += 1
                if not resp:
                    break

                soup = BeautifulSoup(resp.text, 'lxml')

                # Find article links
                article_links = set()
                for a in soup.find_all('a', href=True):
                    href = a['href']
                    parsed = urlparse(href)
                    if site['base'].replace('https://www.', '') in parsed.netloc:
                        if '/category/' not in href and '/tag/' not in href and '/page/' not in href:
                            if href != site['base'] and href != site['base'] + '/':
                                article_links.add(href)

                if not article_links:
                    break

                for article_url in list(article_links)[:10]:
                    resp2 = fetch(article_url)
                    pages_fetched += 1
                    if not resp2:
                        time.sleep(DELAY)
                        continue

                    soup2 = BeautifulSoup(resp2.text, 'lxml')

                    content_div = soup2.find('div', class_=re.compile(r'(entry|post|content|article)'))
                    if not content_div:
                        content_div = soup2.find('article')
                    if not content_div:
                        paragraphs = soup2.find_all('p')
                        text = '\n'.join(p.get_text(strip=True) for p in paragraphs)
                    else:
                        text = content_div.get_text(separator='\n', strip=True)

                    text = clean_text(text)
                    if is_hindi(text) and is_new(text):
                        save_text(output_file, text)
                        docs += 1
                        site_docs += 1

                    time.sleep(DELAY)

                time.sleep(DELAY)

        print(f"    {site['name']}: {site_docs} articles")

    return docs


def scrape_hindi_sahitya(output_file):
    """Scrape Hindi literature/sahitya sites."""
    docs = 0
    pages_fetched = 0

    # Kavitakosh - Hindi poetry repository
    base_url = "https://www.kavitakosh.org"
    poet_listing = f"{base_url}/kk/index.php/श्रेणी:हिन्दी"

    resp = fetch(poet_listing)
    pages_fetched += 1

    if resp:
        soup = BeautifulSoup(resp.text, 'lxml')
        # Find poem/poet links
        links = set()
        for a in soup.find_all('a', href=True):
            href = a['href']
            if '/kk/index.php/' in href and 'श्रेणी' not in href:
                if not href.startswith('http'):
                    href = base_url + href
                links.add(href)

        for link in list(links)[:100]:
            resp2 = fetch(link)
            pages_fetched += 1
            if not resp2:
                time.sleep(DELAY)
                continue

            soup2 = BeautifulSoup(resp2.text, 'lxml')
            content = soup2.find('div', id='mw-content-text')
            if not content:
                content = soup2.find('div', class_=re.compile(r'(content|poem|text)'))

            if content:
                text = content.get_text(separator='\n', strip=True)
                text = clean_text(text)
                if is_hindi(text) and is_new(text):
                    save_text(output_file, text)
                    docs += 1

            if pages_fetched % 50 == 0:
                print(f"    Sahitya: pages={pages_fetched}, docs={docs}")
            time.sleep(DELAY)

    # Gadya Kosh - Hindi prose
    gadya_url = "https://gadyakosh.org/gk/index.php/श्रेणी:हिन्दी_कहानियाँ"
    resp = fetch(gadya_url)
    pages_fetched += 1

    if resp:
        soup = BeautifulSoup(resp.text, 'lxml')
        links = set()
        for a in soup.find_all('a', href=True):
            href = a['href']
            if '/gk/index.php/' in href and 'श्रेणी' not in href:
                if not href.startswith('http'):
                    href = "https://gadyakosh.org" + href
                links.add(href)

        for link in list(links)[:100]:
            resp2 = fetch(link)
            pages_fetched += 1
            if not resp2:
                time.sleep(DELAY)
                continue

            soup2 = BeautifulSoup(resp2.text, 'lxml')
            content = soup2.find('div', id='mw-content-text')
            if content:
                text = content.get_text(separator='\n', strip=True)
                text = clean_text(text)
                if is_hindi(text) and is_new(text):
                    save_text(output_file, text)
                    docs += 1

            time.sleep(DELAY)

    print(f"    Sahitya sites: {docs} articles")
    return docs


# =============================================================================
# MAIN
# =============================================================================

def main():
    """Run all scrapers."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("="*60)
    print("HINDI SOCIAL MEDIA & DISCUSSION SCRAPER")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Delay between requests: {DELAY}s")
    print("="*60)

    # Check current total
    total_existing = sum(
        os.path.getsize(os.path.join(OUTPUT_DIR, f))
        for f in os.listdir(OUTPUT_DIR)
        if f.endswith('.txt')
    ) / (1024 * 1024)
    print(f"\nExisting manual data: {total_existing:.1f} MB")
    print(f"Target: 500 MB")
    print(f"Need: {max(0, 500 - total_existing):.1f} MB more\n")

    start_time = time.time()

    # Run scrapers
    results = {}

    # 1. Reddit
    try:
        results['reddit'] = scrape_reddit()
    except Exception as e:
        print(f"  Reddit scraper error: {e}")
        results['reddit'] = 0

    # 2. Quora Hindi
    try:
        results['quora'] = scrape_quora_hindi()
    except Exception as e:
        print(f"  Quora scraper error: {e}")
        results['quora'] = 0

    # 3. Hindi News
    try:
        results['news'] = scrape_hindi_news()
    except Exception as e:
        print(f"  News scraper error: {e}")
        results['news'] = 0

    # 4. Hindi Blogs
    try:
        results['blogs'] = scrape_hindi_blogs()
    except Exception as e:
        print(f"  Blog scraper error: {e}")
        results['blogs'] = 0

    # Final report
    elapsed = time.time() - start_time
    print("\n" + "="*60)
    print("FINAL REPORT")
    print("="*60)

    output_files = [
        "manual_hindi_reddit.txt",
        "manual_hindi_quora.txt",
        "manual_hindi_news_articles.txt",
        "manual_hindi_blogs.txt",
    ]

    new_data_total = 0
    for fname in output_files:
        fpath = os.path.join(OUTPUT_DIR, fname)
        size = get_file_size_mb(fpath)
        new_data_total += size
        docs = results.get(fname.replace('manual_hindi_', '').replace('.txt', ''), 0)
        print(f"  {fname}: {size:.1f} MB")

    # Total including existing
    total_now = sum(
        os.path.getsize(os.path.join(OUTPUT_DIR, f))
        for f in os.listdir(OUTPUT_DIR)
        if f.endswith('.txt')
    ) / (1024 * 1024)

    print(f"\n  New data collected: {new_data_total:.1f} MB")
    print(f"  Total manual data now: {total_now:.1f} MB")
    print(f"  Target: 500 MB {'[REACHED]' if total_now >= 500 else '[NOT YET]'}")
    print(f"  Time elapsed: {elapsed/60:.1f} minutes")
    print(f"  Documents by source: {results}")


if __name__ == '__main__':
    main()
