"""Official UIT University Website Scraper (uitu.edu.pk) -> SQL Database + ChromaDB RAG."""

from __future__ import annotations

import hashlib
import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

import httpx
from bs4 import BeautifulSoup
from sqlalchemy.orm import Session

from app.db.models import Document, ScrapedPage
from app.services.document_processor import delete_document_complete, ingest_document_bytes
from app.services.knowledge_tree import CATEGORY_TO_FOLDER, write_knowledge_file

ALLOWED_UIT_HOSTS = {"uitu.edu.pk", "www.uitu.edu.pk", "uit.edu", "www.uit.edu"}

DEFAULT_UIT_PAGES: List[Dict[str, str]] = [
    {"url": "https://uitu.edu.pk/who-we-are/", "category": "about"},
    {"url": "https://uitu.edu.pk/vision-mission/", "category": "about"},
    {"url": "https://uitu.edu.pk/how-to-apply/", "category": "admissions"},
    {"url": "https://uitu.edu.pk/fee-structure/", "category": "fees"},
    {"url": "https://uitu.edu.pk/fee-refund-policy/", "category": "fees"},
    {"url": "https://uitu.edu.pk/scholarship/", "category": "scholarships"},
    {"url": "https://uitu.edu.pk/faculty-of-computing-sciences/", "category": "programs"},
    {"url": "https://uitu.edu.pk/faculty-of-computing-sciences/department-of-computer-science/", "category": "programs"},
    {"url": "https://uitu.edu.pk/faculty-of-computing-sciences/faculty/", "category": "faculty"},
    {"url": "https://uitu.edu.pk/faculty-of-engineering-and-technology/", "category": "programs"},
    {"url": "https://uitu.edu.pk/faculty-of-engineering-and-technology/faculty/", "category": "faculty"},
    {"url": "https://uitu.edu.pk/faculty-of-management-and-social-sciences/", "category": "programs"},
    {"url": "https://uitu.edu.pk/faculty-of-management-and-social-sciences/faculty/", "category": "faculty"},
    {"url": "https://uitu.edu.pk/leadership/", "category": "leadership"},
    {"url": "https://uitu.edu.pk/facilities/", "category": "campus"},
    {"url": "https://uitu.edu.pk/library/", "category": "campus"},
    {"url": "https://uitu.edu.pk/uit-university-policies/", "category": "policies"},
    {"url": "https://uitu.edu.pk/faqs/", "category": "faqs"},
    {"url": "https://uitu.edu.pk/contact-us/", "category": "contact"},
    {"url": "https://uitu.edu.pk/accreditations-recognition/", "category": "about"},
]


def _validate_uit_url(url: str) -> str:
    parsed = urlparse(url.strip())
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"Unsupported URL scheme for '{url}'.")
    host = (parsed.hostname or "").lower()
    if host not in ALLOWED_UIT_HOSTS:
        raise ValueError(f"Security guardrail: scraping is restricted to official UIT domains ({', '.join(sorted(ALLOWED_UIT_HOSTS))}).")
    return url.strip()


def _extract_clean_text(html: str, url: str) -> tuple[str, str]:
    soup = BeautifulSoup(html, "html.parser")
    raw_title = soup.title.get_text(" ", strip=True) if soup.title else url
    title = re.sub(r"\s+[–—-]\s+UITU.*$", "", raw_title).strip() or url

    for tag in soup(["script", "style", "noscript", "header", "footer", "nav", "svg", "form", "iframe"]):
        tag.decompose()

    main = soup.find("main") or soup.find("article") or soup.body or soup
    lines = []
    seen = set()
    for line in main.get_text("\n").splitlines():
        cleaned = re.sub(r"\s+", " ", line).strip()
        if len(cleaned) < 3 or cleaned.lower() in ("search for:", "skip to content"):
            continue
        if cleaned in seen:
            continue
        seen.add(cleaned)
        lines.append(cleaned)

    body_text = "\n".join(lines)
    return title[:250], body_text


def scrape_uit_website(
    db: Session,
    *,
    urls: Optional[List[str]] = None,
    uploaded_by: Optional[int] = None,
    max_pages: int = 20,
) -> Dict[str, Any]:
    """Scrape official UIT University pages, store in `scraped_pages`, and index into RAG Vector DB."""
    targets: List[Dict[str, str]]
    if urls:
        targets = [{"url": _validate_uit_url(u), "category": "custom"} for u in urls[:max_pages]]
    else:
        targets = DEFAULT_UIT_PAGES[:max_pages]

    scraped_count = 0
    updated_count = 0
    unchanged_count = 0
    failed: List[Dict[str, str]] = []
    processed_pages: List[Dict[str, Any]] = []

    headers = {
        "User-Agent": "UIT-AI-Companion-AcademicBot/1.0 (+https://uitu.edu.pk/)",
        "Accept": "text/html,application/xhtml+xml",
    }

    with httpx.Client(follow_redirects=True, timeout=18.0, headers=headers) as client:
        for item in targets:
            url = item["url"]
            category = item["category"]
            try:
                resp = client.get(url)
                if resp.status_code >= 400:
                    failed.append({"url": url, "error": f"HTTP {resp.status_code}"})
                    continue

                title, text = _extract_clean_text(resp.text, url)
                if len(text) < 60:
                    failed.append({"url": url, "error": "Insufficient readable text extracted"})
                    continue

                formatted = f"# {title}\nOfficial Source URL: {url}\nCategory: {category}\n\n{text}"
                content_bytes = formatted.encode("utf-8")
                content_hash = hashlib.sha256(content_bytes).hexdigest()

                existing = db.query(ScrapedPage).filter(ScrapedPage.url == url).first()
                if existing and existing.content_hash == content_hash and existing.document_id:
                    unchanged_count += 1
                    processed_pages.append({
                        "url": url,
                        "title": existing.title,
                        "category": existing.category,
                        "status": "unchanged",
                        "chars": len(text),
                    })
                    continue

                # Replace stale indexed document if page content changed
                if existing and existing.document_id:
                    old_doc = db.get(Document, existing.document_id)
                    if old_doc:
                        delete_document_complete(db, old_doc)

                slug = re.sub(r"[^a-z0-9]+", "_", urlparse(url).path.strip("/").lower()).strip("_") or "home"
                doc = ingest_document_bytes(
                    db,
                    title=f"UIT Website: {title}",
                    filename=f"uitu_{slug}.md",
                    content=content_bytes,
                    doc_type="uit_website",
                    uploaded_by=uploaded_by,
                    access_level="public",
                    source_url=url,
                    skip_if_duplicate=True,
                )

                if existing:
                    existing.title = title
                    existing.category = category
                    existing.content_text = text
                    existing.content_hash = content_hash
                    existing.http_status = resp.status_code
                    existing.document_id = doc.id
                    existing.scraped_at = datetime.now(timezone.utc)
                    updated_count += 1
                    status_label = "updated"
                else:
                    db.add(
                        ScrapedPage(
                            url=url,
                            title=title,
                            category=category,
                            content_text=text,
                            content_hash=content_hash,
                            http_status=resp.status_code,
                            document_id=doc.id,
                        )
                    )
                    scraped_count += 1
                    status_label = "scraped"

                db.commit()
                write_knowledge_file(
                    folder=CATEGORY_TO_FOLDER.get(category.lower(), "policies_and_campus"),
                    slug=title,
                    title=title,
                    content=text,
                    source_url=url,
                )
                processed_pages.append({
                    "url": url,
                    "title": title,
                    "category": category,
                    "status": status_label,
                    "chars": len(text),
                    "chunks": doc.chunk_count,
                })
            except Exception as exc:
                db.rollback()
                failed.append({"url": url, "error": str(exc)[:140]})

    return {
        "total_attempted": len(targets),
        "newly_scraped": scraped_count,
        "updated": updated_count,
        "unchanged": unchanged_count,
        "failed_count": len(failed),
        "failed": failed,
        "pages": processed_pages,
    }


def _categorize_uit_url(url: str, default_category: str = "campus") -> str:
    ul = url.lower()
    if "/member/" in ul or "/teams/" in ul or "/faculty-directory/" in ul:
        return "faculty"
    if "/rt-program/" in ul:
        return "programs"
    if "/rt-research/" in ul or "merl" in ul or "quantum" in ul or "lab" in ul or "oric" in ul or "research" in ul:
        return "research"
    if "career" in ul or "/job/" in ul:
        return "careers"
    if "fee" in ul or "refund" in ul:
        return "fees"
    if "scholarship" in ul or "financial-aid" in ul:
        return "scholarships"
    if "apply" in ul or "admission" in ul:
        return "admissions"
    if "faculty-of-" in ul or "department-of-" in ul:
        return "departments"
    if "polic" in ul or "qec" in ul or "rules" in ul:
        return "policies"
    if "faq" in ul:
        return "faqs"
    if "contact" in ul:
        return "contact"
    if "vision" in ul or "mission" in ul or "who-we-are" in ul or "accreditation" in ul or "vice-chancellor" in ul:
        return "about"
    return default_category


def sync_uit_public_sitemap(max_workers: int = 3) -> Dict[str, Any]:
    """Fetch official uitu.edu.pk sitemaps and organize public pages into data/uit_knowledge/<folder>/."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    headers = {
        "User-Agent": "UIT-AI-Companion-AcademicBot/1.0 (+https://uitu.edu.pk/)",
        "Accept": "text/html,application/xhtml+xml",
    }
    sitemaps = [
        ("https://uitu.edu.pk/wp-sitemap-posts-ex_team-1.xml", "faculty"),
        ("https://uitu.edu.pk/wp-sitemap-posts-teams-1.xml", "leadership"),
        ("https://uitu.edu.pk/wp-sitemap-posts-rt-program-1.xml", "programs"),
        ("https://uitu.edu.pk/wp-sitemap-posts-rt-research-1.xml", "research"),
        ("https://uitu.edu.pk/wp-sitemap-posts-page-1.xml", "page"),
    ]
    key_page_keywords = (
        "merl", "quantum", "research", "lab", "oric", "qec", "career", "library",
        "facilit", "faculty-directory", "faculty-of-", "department-of-", "admission",
        "apply", "fee", "refund", "scholarship", "polic", "faq", "contact",
        "vision", "mission", "who-we-are", "vice-chancellor", "accreditation",
        "student-affairs", "campus", "academic", "dean", "hod", "leadership",
    )

    targets: List[tuple[str, str]] = []
    seen_urls: set[str] = set()
    with httpx.Client(follow_redirects=True, timeout=15.0, headers=headers) as client:
        for sm_url, kind in sitemaps:
            try:
                resp = client.get(sm_url)
                if resp.status_code != 200:
                    continue
                locs = re.findall(r"<loc>(.*?)</loc>", resp.text)
                for url in locs:
                    u = url.strip()
                    if u in seen_urls:
                        continue
                    if kind == "page" and not any(k in u.lower() for k in key_page_keywords):
                        continue
                    seen_urls.add(u)
                    targets.append((u, _categorize_uit_url(u, default_category="campus" if kind == "page" else kind)))
            except Exception:
                continue

    saved = 0
    failed = 0
    by_folder: Dict[str, int] = {}

    def _fetch_and_write(item: tuple[str, str]) -> Optional[str]:
        url, category = item
        try:
            with httpx.Client(follow_redirects=True, timeout=12.0, headers=headers) as c:
                r = c.get(url)
                if r.status_code >= 400:
                    return None
                title, text = _extract_clean_text(r.text, url)
                if len(text) < 40:
                    return None
                folder = CATEGORY_TO_FOLDER.get(category, "policies_and_campus")
                slug = urlparse(url).path.strip("/").split("/")[-1] or title
                write_knowledge_file(folder=folder, slug=slug, title=title, content=text, source_url=url)
                return folder
        except Exception:
            return None

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_fetch_and_write, t) for t in targets]
        for fut in as_completed(futures):
            folder = fut.result()
            if folder:
                saved += 1
                by_folder[folder] = by_folder.get(folder, 0) + 1
            else:
                failed += 1

    return {"total_urls": len(targets), "saved": saved, "failed": failed, "by_folder": by_folder}


def list_scraped_pages(db: Session) -> List[Dict[str, Any]]:
    rows = db.query(ScrapedPage).order_by(ScrapedPage.scraped_at.desc()).all()
    return [
        {
            "id": r.id,
            "url": r.url,
            "title": r.title,
            "category": r.category,
            "http_status": r.http_status,
            "chars": len(r.content_text),
            "preview": r.content_text[:240].replace("\n", " "),
            "document_id": r.document_id,
            "scraped_at": r.scraped_at.isoformat() if r.scraped_at else "",
        }
        for r in rows
    ]
