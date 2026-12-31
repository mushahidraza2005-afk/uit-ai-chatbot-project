from __future__ import annotations

import asyncio
import logging
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

from app.db.models import AppSetting
from app.db.session import SessionLocal
from app.services.uit_scraper import scrape_uit_website

logger = logging.getLogger(__name__)
UIT_TIMEZONE = ZoneInfo("Asia/Karachi")
LAST_SCRAPE_SETTING = "uit_daily_scrape_date"


def scrape_uit_site_if_due(today: date | None = None) -> bool:
    scrape_date = today or datetime.now(UIT_TIMEZONE).date()
    date_value = scrape_date.isoformat()
    db = SessionLocal()
    try:
        last_scrape = db.get(AppSetting, LAST_SCRAPE_SETTING)
        if last_scrape and last_scrape.value == date_value:
            return False

        result = scrape_uit_website(db, uploaded_by=None, max_pages=16)
        db.merge(AppSetting(key=LAST_SCRAPE_SETTING, value=date_value))
        db.commit()

        if result["failed_count"]:
            logger.warning(
                "Daily UIT website sync on %s completed with %s/%s failed pages.",
                date_value,
                result["failed_count"],
                result["total_attempted"],
            )
        else:
            logger.info(
                "Daily UIT website sync on %s completed; scraped=%s updated=%s unchanged=%s.",
                date_value,
                result["newly_scraped"],
                result["updated"],
                result["unchanged"],
            )
        return True
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def seconds_until_next_uit_day(now: datetime | None = None) -> float:
    current = now or datetime.now(UIT_TIMEZONE)
    if current.tzinfo is None:
        current = current.replace(tzinfo=UIT_TIMEZONE)
    next_day = current.astimezone(UIT_TIMEZONE).date() + timedelta(days=1)
    next_midnight = datetime.combine(next_day, time.min, tzinfo=UIT_TIMEZONE)
    return max(1.0, (next_midnight - current.astimezone(UIT_TIMEZONE)).total_seconds())


async def run_daily_uit_scraper() -> None:
    while True:
        try:
            await asyncio.to_thread(scrape_uit_site_if_due)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Daily UIT website scrape failed.")
        await asyncio.sleep(seconds_until_next_uit_day())
