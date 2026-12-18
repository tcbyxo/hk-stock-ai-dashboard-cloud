"""
逐一測試新聞來源有冇通。執行：
    python verify_sources.py 0700.HK 騰訊控股
"""
import sys

import pandas as pd

from news_fetcher import source_report

ticker = sys.argv[1] if len(sys.argv) > 1 else "0700.HK"
name = sys.argv[2] if len(sys.argv) > 2 else "騰訊控股"

print(f"測試來源：{ticker} / {name}\n")
df = source_report(ticker, name)
print(df.to_string(index=False))

dead = df[df["count"] == 0]["source"].tolist()
if dead:
    print(f"\n⚠️ 以下來源抓唔到嘢，請檢查 URL / API key：")
    for d in dead:
        print(f"   - {d}")
print("\n提示：HKEX 屬 best-effort，抓唔到係預期之内，唔影響主功能。")