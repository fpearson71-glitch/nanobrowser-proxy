import os
import re
import struct
import urllib.parse
from io import BytesIO

import requests
from bs4 import BeautifulSoup
from flask import Flask, Response, request
from PIL import Image

app = Flask(__name__)

# Optional API keys (set as environment variables on Render):
# - GEMINI_API_KEY: free key from Google AI Studio (https://google.com) to generate AI Overviews
# - SERPAPI_KEY: optional key if you want native Google Search + Google AI Overview extraction
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
SERPAPI_KEY = os.environ.get("SERPAPI_KEY", "")

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Linux; Android 15; Pixel 10a) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Mobile Safari/537.36"
    )
}


def clean_text(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").replace("|", "-")).strip()


def image_to_rgb565_block(img_url: str, max_w: int = 200, max_h: int = 160) -> bytes:
    """Download an image, resize for the 240x432 screen, and pack as little-endian RGB565."""
    try:
        r = requests.get(img_url, headers=HEADERS, timeout=5)
        r.raise_for_status()
        im = Image.open(BytesIO(r.content)).convert("RGB")

        if im.width > max_w:
            ratio = max_w / float(im.width)
            im = im.resize((max_w, max(1, int(im.height * ratio))), Image.Resampling.LANCZOS)

        if im.height > max_h:
            ratio = max_h / float(im.height)
            im = im.resize((max(1, int(im.width * ratio)), max_h), Image.Resampling.LANCZOS)

        raw = bytearray()
        for r_px, g_px, b_px in im.getdata():
            rgb565 = ((r_px & 0xF8) << 8) | ((g_px & 0xFC) << 3) | (b_px >> 3)
            raw += struct.pack("<H", rgb565)

        header = f"@IMG|{im.width}|{im.height}|{len(raw)}\n".encode("utf-8")
        return header + bytes(raw) + b"\n"
    except Exception:
        return b""


def generate_gemini_overview(query: str, snippets: list[str]) -> str:
    """Generate a concise 3-sentence AI Overview from search snippets using Gemini Flash."""
    if not GEMINI_API_KEY or not snippets:
        return ""
    try:
        context = "\n".join(f"- {s}" for s in snippets[:5])
        prompt = (
            f"Write a clear, direct 3-sentence AI Overview answering '{query}' "
            f"using these search results:\n{context}"
        )
        url = (
            "https://googleapis.com"
            f"gemini-2.5-flash:generateContent?key={GEMINI_API_KEY}"
        )
        resp = requests.post(
            url,
            json={"contents": [{"parts": [{"text": prompt}]}]},
            timeout=6,
        )
        data = resp.json()
        candidates = data.get("candidates", [])
        if not candidates:
            return ""
        parts = candidates[0].get("content", {}).get("parts", [])
        if not parts:
            return ""
        return clean_text(parts[0].get("text", ""))
    except Exception:
        return ""


def fetch_wikipedia(topic: str, load_images: bool) -> bytes:
    """Fetch a Wikipedia summary, optional thumbnail, and clickable internal links."""
    out = bytearray()
    search_url = (
        "https://wikipedia.org"
        f"&search={urllib.parse.quote(topic)}&limit=1&format=json"
    )
    sr = requests.get(search_url, headers=HEADERS, timeout=6).json()
    title = sr[1][0] if sr and len(sr) > 1 and sr[1] else topic

    sum_url = f"https://wikipedia.org{urllib.parse.quote(title)}"
    data = requests.get(sum_url, headers=HEADERS, timeout=6).json()

    out += f"@H1|{clean_text(data.get('title', title))}\n".encode("utf-8")
    if data.get("extract"):
        out += f"@P|{clean_text(data['extract'])}\n".encode("utf-8")

    if load_images and data.get("thumbnail", {}).get("source"):
        out += image_to_rgb565_block(data["thumbnail"]["source"])

    html_url = f"https://wikipedia.org{urllib.parse.quote(title)}"
    page = requests.get(html_url, headers=HEADERS, timeout=6)
    if page.ok:
        soup = BeautifulSoup(page.text, "html.parser")
        seen = set()
        for a in soup.select("a[href^='./']"):
            href = a.get("href", "")[2:]
            label = clean_text(a.get_text())
            if href and ":" not in href and label and href not in seen:
                seen.add(href)
                out += f"@LINK|w {href.replace('_', ' ')}|{label}\n".encode("utf-8")
                if len(seen) >= 15:
                    break

    return bytes(out)


def fetch_webpage(url: str, load_images: bool) -> bytes:
    """Convert any clicked webpage into clean headings, paragraphs, clickable links, and images."""
    if not url.startswith(("http://", "https://")):
        url = "https://" + url

    r = requests.get(url, headers=HEADERS, timeout=8)
    soup = BeautifulSoup(r.text, "html.parser")

    out = bytearray()
    title = clean_text(soup.title.string if soup.title and soup.title.string else url)
    out += f"@H1|{title}\n".encode("utf-8")

    imgs_added = 0
    links_added = 0

    for tag in soup.find_all(["h1", "h2", "h3", "p", "a", "img"]):
        if tag.name in ("h1", "h2", "h3"):
            t = clean_text(tag.get_text())
            if len(t) > 2:
                out += f"@H1|{t}\n".encode("utf-8")
        elif tag.name == "p":
            t = clean_text(tag.get_text())
            if len(t) > 15:
                out += f"@P|{t}\n".encode("utf-8")
        elif tag.name == "a" and links_added < 25:
            href = tag.get("href", "")
            label = clean_text(tag.get_text())
            if href and label and not href.startswith(("#", "javascript:")):
                full_url = urllib.parse.urljoin(url, href)
                out += f"@LINK|{full_url}|{label}\n".encode("utf-8")
                links_added += 1
        elif tag.name == "img" and load_images and imgs_added < 3:
            src = tag.get("src", "")
            if src and not src.startswith("data:"):
                full_img = urllib.parse.urljoin(url, src)
                block = image_to_rgb565_block(full_img)
                if block:
                    out += block
                    imgs_added += 1

        if len(out) > 75_000:
            break

    return bytes(out)


def fetch_search_with_ai_overview(query: str) -> bytes:
    """Search with native Google AI Overview (via SerpApi) or FrogFind + Gemini AI Overview."""
    out = bytearray()
    out += f"@H1|Search: {clean_text(query)}\n".encode("utf-8")

    # 1. Optional SerpApi path (native Google AI Overview + organic links)
    if SERPAPI_KEY:
        try:
            r = requests.get(
                "https://serpapi.com",
                params={"q": query, "api_key": SERPAPI_KEY, "engine": "google"},
                timeout=8,
            ).json()
            ai = r.get("ai_overview", {})
            ai_blocks = ai.get("text_blocks", [])
            ai_text = clean_text(" ".join(b.get("snippet", "") for b in ai_blocks))
            if ai_text:
                out += f"@AI|{ai_text}\n".encode("utf-8")

            for res in r.get("organic_results", [])[:12]:
                title = clean_text(res.get("title", ""))
                link = res.get("link", "")
                snip = clean_text(res.get("snippet", ""))
                if link and title:
                    out += f"@LINK|{link}|{title}\n".encode("utf-8")
                if snip:
                    out += f"@P|{snip}\n".encode("utf-8")

            if len(out) > 60:
                return bytes(out)
        except Exception:
            pass

    # 2. Free FrogFind search + optional Gemini AI Overview
    ff_url = f"http://frogfind.com{urllib.parse.quote(query)}"
    r = requests.get(ff_url, headers=HEADERS, timeout=8)
    soup = BeautifulSoup(r.text, "html.parser")

    results = []
    snippets = []
    for a in soup.select("a[href*='read.php']"):
        raw_href = a.get("href", "")
        parsed = urllib.parse.parse_qs(urllib.parse.urlparse(raw_href).query)
        target = parsed.get("a", [""])[0]
        title = clean_text(a.get_text())
        if target and title:
            results.append((target, title))

    for p in soup.find_all("p"):
        t = clean_text(p.get_text())
        if len(t) > 25:
            snippets.append(t)

    ai_summary = generate_gemini_overview(query, snippets)
    if ai_summary:
        out += f"@AI|{ai_summary}\n".encode("utf-8")

    for idx, (target, title) in enumerate(results[:12]):
        out += f"@LINK|{target}|{title}\n".encode("utf-8")
        if idx < len(snippets):
            out += f"@P|{snippets[idx]}\n".encode("utf-8")

    return bytes(out)


@app.route("/")
def health():
    return "NanoBrowser Proxy OK\n"


@app.route("/browse")
def browse():
    q = (request.args.get("q") or "").strip()
    load_images = request.args.get("img", "0") == "1"

    try:
        if not q:
            body = b"@P|Enter a query or URL.\n"
        elif q.lower().startswith("w "):
            body = fetch_wikipedia(q[2:].strip(), load_images)
        elif q.startswith(("http://", "https://")) or ("." in q and " " not in q):
            body = fetch_webpage(q, load_images)
        else:
            body = fetch_search_with_ai_overview(q)
    except Exception as e:
        body = f"@P|Proxy error: {clean_text(str(e))}\n".encode("utf-8")

    return Response(body, mimetype="application/octet-stream")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 8080)))
