# Biathlon World Cup 2026/27 — season dashboard

Interactive season dashboard: World Cup standings, every race by location, position after each shooting,
ski and range ranks, what-if scenarios, routes to victory and each skier compared with themselves.

- `index.html` — the page (uses d3 from jsDelivr)
- `data/` — one JSON file per race plus `races.json`, `standings.json` and `points.json`

Data: IBU Competition Analysis reports and World Cup scores (biathlonresults.com).
- `data/teamdays.json`, `data/weather.json` — team ski days and race weather, built by `scripts/team_days.py` (run it after adding a race weekend)
