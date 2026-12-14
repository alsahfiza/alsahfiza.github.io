---
bi_key: aw-orders
# file: _powerbi/Adventure Works Sales.md
layout:      project
title:       Adventure Works Sales Report
date:        01 Aug 2024
image:
  path:       /assets/powerbi/Adventure_Works_Sales.png
  srcset:
    1920w:   /assets/powerbi/Adventure_Works_Sales.png
    960w:    /assets/powerbi/Adventure_Works_Sales.png
    480w:    /assets/powerbi/Adventure_Works_Sales.png

description: >
  Which regions gained the most order volume?
report_pdf: /assets/reports/Adventure_Works_Sales.pdf
links:
  - title:   View (Microsoft sign-in required)
    url:     https://app.powerbi.com/reportEmbed?reportId=561c2cde-2fe8-47ec-8fab-195e8eab9b51&autoAuth=true&ctid=801585e2-0e6a-4322-a002-e7fc8457bab4
featured:    false
---

**Training project using Microsoft sample data.**

## Did order quantity rise in every region?

Order quantity increased from February to April across all three regions. The status cards show 199K shipped, 98K processing and 49K cancelled. The table separately tracks order quantity and order totals.

## How I compared the figures

I compared the change in units from February to April within each region and reviewed fulfillment status separately. A single order can contain several units.

## What to check next

Check the unit used for each status card before calculating a cancellation rate. To count orders, use distinct order IDs and assign each order a single status.
