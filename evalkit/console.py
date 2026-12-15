"""Çıktı UTF-8 olmayan bir yere yönlendirilirse (ör. Batı Avrupa Windows'unda `> log.txt`) Türkçe harf koşuyu öldürmesin."""
import sys


def safe_console() -> None:
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(errors="replace")
        except Exception:
            pass
