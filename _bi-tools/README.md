# Shared indicators — private preview

The preview covers 17 portfolio reports and one Saudi market prototype. The 108 public observations are selected examples from existing portfolio reports and the November 2026 UNESCO UIS extract. They cover 22 series. Static images, PDFs and historical case studies retain their original filters. These extracts cannot recreate the original underlying datasets, relationships, filters or DAX.

## Local verification

1. Keep the folder structure. Open `assets/bi/metrics.json` in a text editor to inspect the data. The example input is `_bi-tools/approved.csv`. Use only approved, public aggregates. Never add protected rows, personal records or credentials.
2. In a copy of a report, add a blank Power Query, open Advanced Editor and paste the corresponding query from `_bi-tools/local`. Replace C:\Data\metrics.json with the absolute local path. Use a separate table called PortfolioIndicators. Each file filters one project. Filter to one metric and unit before charting Category against Amount. Percentage values are already on the 0–100 scale. Do not sum rates, totals and subtotals together.
3. In a separate test copy of the CSV change one value. Run `python _bi-tools/refresh.py update test.csv` from the extracted root. The script validates keys and values, then atomically replaces the feed. In Desktop, refresh the new query. Compare against the new JSON. The standalone HTML preview is isolated and includes its own simulation. Local templates require Python 3 for CSV conversion. No script publishes data.

## After approval

The web templates in `_bi-tools/queries` target the future public GitHub Pages feed. They cannot run against that address before deployment. Connect the website and the report to the same approved upstream feed. Use the public web connector only for public aggregate data. Map visuals and measures individually in copies of the original models, reconcile totals and configure scheduled refresh in the service. These M templates have not been executed in Power BI. The website checks on load, on returning to the page and every five minutes while visible. Hosting cache and Power BI refresh schedules can delay updates. There is no automatic write from Power BI back to the website.

Only the data view and explicitly wired chart values change. Exporting a new PDF, editing report formatting or changing a filter in a report does not change the feed. The historical market downloads and examples cover 2013–2025. Extending the date range requires updating the model and source labels. Verify publication rights before adding new fields.

Documentation
- https://learn.microsoft.com/en-us/power-query/connectors/web/web
- https://learn.microsoft.com/en-us/power-bi/connect-data/refresh-scheduled-refresh
