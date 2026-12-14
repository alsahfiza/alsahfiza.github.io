-- Saudi Arabia / UNESCO UIS, November 2026 release. SQLite 3.
-- Private counts are derived from national enrollment and published shares.
CREATE TABLE market(year INTEGER PRIMARY KEY, total INTEGER, private_pct REAL, public_pct REAL, female INTEGER, male INTEGER,
CHECK(total=female+male AND abs(private_pct+public_pct-100)<0.001));
INSERT INTO market VALUES
(2013, 1356602, 5.53729, 94.46271, 650201, 706401),
(2014, 1496730, 4.98213, 95.01787, 726942, 769788),
(2015, 1527769, 5.15772, 94.84228, 749375, 778394),
(2016, 1622441, 5.46806, 94.53194, 792832, 829609),
(2017, 1680913, 5.08242, 94.91758, 809119, 871794),
(2018, 1620491, 4.84909, 95.15091, 800780, 819711),
(2019, 1653069, 4.53048, 95.46952, 824151, 828918),
(2020, 1602603, 5.47366, 94.52634, 801107, 801496),
(2021, 1573268, 5.25721, 94.74279, 756868, 816400),
(2022, 1572022, 6.64227, 93.35773, 790136, 781886),
(2024, 2010258, 6.42067, 93.57933, 944740, 1065518),
(2025, 2107421, 9.4711, 90.5289, 999402, 1108019);
CREATE VIEW annual AS
SELECT *, CAST(round(total*private_pct/100.0) AS INTEGER) AS private_est
FROM market;
-- A calendar join leaves year-on-year comparisons blank after a gap.
SELECT a.*, a.total-b.total AS total_change, a.private_est-b.private_est AS private_change,
round(a.private_pct-b.private_pct,5) AS change_pp
FROM annual a LEFT JOIN annual b ON b.year=a.year-1 ORDER BY a.year;
