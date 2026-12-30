# Pimp My Stock

A Rust CLI that maintains S&P 500 adjusted-price history, calculates five-session forecasts with five methods, and regenerates a static HTML dashboard.

## Project structure

- `src/main.rs` — command-line actions, app-data paths, and daily workflow.
- `src/provider.rs` — S&P constituents and Yahoo Finance chart-history ingestion.
- `src/db.rs` — SQLite schema and persistence.
- `src/forecast.rs` — regression, historical-pattern matching, two feedforward neural networks, and walk-forward error estimates.
- `src/site.rs` — static dashboard rendering.
- `templates/` — HTML and CSS templates.

## Storage and dependencies

The database is `pimp-my-stock.sqlite3` in the platform's standard application data directory (`%APPDATA%\PimpMyStock\PimpMyStock` on Windows, the application data directory on macOS/Linux). `--data-dir` overrides it.

The SQLite schema stores:

- `stocks(ticker, name, sector)` and `prices(ticker, date, close)` with a foreign key and `(ticker, date)` primary key.
- `pattern_windows` for persisted normalized 21-session inputs and their known five-session targets.
- `forecasts`, `error_metrics`, and `model_weights` (one row per neural network) for generated results and the serialized networks.

The crate uses `clap` for CLI parsing, `directories` for platform paths, `reqwest` and `scraper` for public data, `rusqlite` for SQLite, `serde` for model persistence, and `chrono` for dates. Price history uses Yahoo's split-adjusted daily close (not dividend-adjusted close), so historical levels remain comparable without dividend-driven retroactive rescaling. If Yahoo reports a new split, that stock's full history and pattern windows are refreshed before recalculating the dashboard. The constituent list is the S&P Dow Jones Indices list mirrored by Wikipedia.

## Usage

```text
cargo run --release -- --init
cargo run --release -- --update
cargo run --release -- --train
cargo run --release -- --build-site
```

Running without an action performs initialization if needed, updates prices, refreshes forecasts, and writes the dashboard to `<data-dir>/site/`. `--update` performs the same daily refresh. `--train` updates available data and explicitly retrains the networks. The networks are also retrained automatically when either is missing, when no error metrics are stored, or when at least 30 calendar days have elapsed between their training date and the latest stored session.

The provider response determines the available trading sessions, so weekends and NYSE holidays are skipped without a manually maintained holiday table. Yahoo Finance and Wikipedia are public third-party sources and may change or rate-limit requests; failures are reported and do not silently create partial constituent lists.

## Scheduling

Schedule the executable daily at approximately **3:30 PM America/New_York**, Monday through Friday; the ingestion step stores only sessions that the provider has published, naturally skipping holidays. For example, on a server with `cron` and a correctly configured timezone:

```cron
30 15 * * 1-5 /path/to/pimp-my-stock --update
```

On Windows, create a Task Scheduler task for weekdays at 3:30 PM Eastern and run `pimp-my-stock.exe --update`. Ensure the host observes Eastern time across daylight-saving changes. The executable can also be run manually with any of the flags above.

## Forecasting notes

Linear and quadratic regressions fit the latest 21 closes and evaluate five trading sessions beyond the final observed point. Historical matching compares normalized 21-session windows by L1 distance and averages the ten nearest known targets. Two neural networks share the same shape (two tanh hidden layers and one linear output), training windows, and schedule, so the error table compares their input and target representations. `neural` reads the 21 closes divided by the window's high and predicts the future close on that scale; `neural (returns)` reads the 20 daily % changes and predicts the five-session change directly, so an output of 0 means no change. Both are trained on absolute error, the measure the error table ranks by, with the learning rate halved after each of the eight passes so the fixed-size absolute-error steps settle. Weights are stored in SQLite. Training uses an earlier chronological portion of the available samples, with error metrics evaluated on every non-overlapping five-session period of each stock after the training cutoff, so the scores span hundreds of market weeks rather than a handful. Forecast errors are the absolute difference, in percentage points, between a method's projected and the actual five-session percentage change, both measured from the last close of the 21-session window, so errors are comparable across stocks with different price levels. The error table also lists a "no change" baseline that always projects 0%, each method's hit rate (how often it correctly projected whether the price would rise), and its pick return (the average actual change of the samples it projected to rise; for the baseline, the average of all samples). The "Lowest-error methods" signal ignores the baseline.

These are heuristic projections, not investment advice.
