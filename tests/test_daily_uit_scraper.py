from datetime import date, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo
import sys
import os

from sqlalchemy import create_engine
from sqlalchemy.orm import Session

BACKEND_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_ROOT))
os.environ["SUPABASE_DATABASE_URL"] = ""
os.environ["SUPABASE_URL"] = " "
os.environ["SUPABASE_PUBLISHABLE_KEY"] = " "
os.environ["AUTO_SCRAPE_UIT_DAILY"] = "false"

from app.db.models import AppSetting, Base
from app.services import daily_uit_scraper


def test_daily_scrape_runs_once_per_date(monkeypatch: Any) -> None:
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    calls: list[int | None] = []

    def fake_scrape(_db: Session, **kwargs: Any) -> dict[str, int]:
        calls.append(kwargs["uploaded_by"])
        return {
            "failed_count": 0,
            "total_attempted": 16,
            "newly_scraped": 1,
            "updated": 0,
            "unchanged": 15,
        }

    monkeypatch.setattr(daily_uit_scraper, "SessionLocal", lambda: Session(engine))
    monkeypatch.setattr(daily_uit_scraper, "scrape_uit_website", fake_scrape)

    assert daily_uit_scraper.scrape_uit_site_if_due(date(2026, 5, 1)) is True
    assert daily_uit_scraper.scrape_uit_site_if_due(date(2026, 5, 1)) is False
    assert daily_uit_scraper.scrape_uit_site_if_due(date(2026, 5, 2)) is True
    assert calls == [None, None]

    with Session(engine) as db:
        assert db.get(AppSetting, daily_uit_scraper.LAST_SCRAPE_SETTING).value == "2026-05-02"


def test_next_scrape_is_scheduled_at_karachi_midnight() -> None:
    current = datetime(2026, 5, 1, 23, 30, tzinfo=ZoneInfo("Asia/Karachi"))

    assert daily_uit_scraper.seconds_until_next_uit_day(current) == 30 * 60
