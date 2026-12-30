use anyhow::{Context, Result};
use rusqlite::{Connection, params};
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Stock {
    pub ticker: String,
    pub name: String,
    pub sector: String,
}

#[derive(Debug, Clone)]
pub struct Price {
    pub date: String,
    pub close: f64,
}

#[derive(Debug, Clone)]
pub struct Forecast {
    pub ticker: String,
    pub name: String,
    pub method: String,
    pub projected_price: f64,
}

/// Errors are in percentage points; hit rate and pick return are percentages.
#[derive(Debug, Clone)]
pub struct ErrorMetric {
    pub method: String,
    pub mean_abs_error: f64,
    pub stddev_abs_error: f64,
    pub hit_rate: Option<f64>,
    pub pick_return: Option<f64>,
    pub sample_count: usize,
}

pub fn open(path: &Path) -> Result<Connection> {
    let conn =
        Connection::open(path).with_context(|| format!("opening database {}", path.display()))?;
    conn.pragma_update(None, "foreign_keys", "ON")?;
    create_schema(&conn)?;
    Ok(conn)
}

pub fn create_schema(conn: &Connection) -> Result<()> {
    let version: i64 = conn.pragma_query_value(None, "user_version", |row| row.get(0))?;
    if version < 2 {
        // Older metrics are in dollars or lack hit rates, pick returns and the baseline.
        conn.execute_batch("DROP TABLE IF EXISTS error_metrics; PRAGMA user_version = 2;")?;
    }
    if version < 4 {
        // Older versions stored one network per database or trained on squared error.
        conn.execute_batch("DROP TABLE IF EXISTS model_weights; PRAGMA user_version = 4;")?;
    }
    if version < 5 {
        // Version 4 scored errors on only about 21 dates shared by all stocks.
        conn.execute_batch("DROP TABLE IF EXISTS error_metrics; PRAGMA user_version = 5;")?;
    }
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS stocks (
            ticker TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            sector TEXT NOT NULL DEFAULT ''
        );
        CREATE TABLE IF NOT EXISTS prices (
            ticker TEXT NOT NULL REFERENCES stocks(ticker) ON DELETE CASCADE,
            date TEXT NOT NULL,
            close REAL NOT NULL CHECK(close > 0),
            PRIMARY KEY(ticker, date)
        );
        CREATE INDEX IF NOT EXISTS prices_by_date ON prices(date);
        CREATE TABLE IF NOT EXISTS pattern_windows (
            ticker TEXT NOT NULL REFERENCES stocks(ticker) ON DELETE CASCADE,
            window_start TEXT NOT NULL,
            max_val REAL NOT NULL CHECK(max_val > 0),
            normalized TEXT NOT NULL,
            target_norm REAL NOT NULL,
            PRIMARY KEY(ticker, window_start)
        );
        CREATE TABLE IF NOT EXISTS forecasts (
            ticker TEXT NOT NULL REFERENCES stocks(ticker) ON DELETE CASCADE,
            method TEXT NOT NULL,
            forecast_date TEXT NOT NULL,
            projected_price REAL NOT NULL,
            computed_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY(ticker, method)
        );
        CREATE TABLE IF NOT EXISTS error_metrics (
            method TEXT PRIMARY KEY,
            mean_abs_error REAL NOT NULL,
            stddev_abs_error REAL NOT NULL,
            hit_rate REAL,
            pick_return REAL,
            sample_count INTEGER NOT NULL,
            computed_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS model_weights (
            method TEXT PRIMARY KEY,
            weights_json TEXT NOT NULL,
            trained_until TEXT NOT NULL,
            trained_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );",
    )?;
    Ok(())
}

pub fn stock_count(conn: &Connection) -> Result<usize> {
    Ok(conn.query_row("SELECT COUNT(*) FROM stocks", [], |row| row.get(0))?)
}

pub fn replace_stocks(conn: &Connection, stocks: &[Stock]) -> Result<()> {
    let tx = conn.unchecked_transaction()?;
    {
        let mut stmt = tx.prepare(
            "INSERT INTO stocks(ticker, name, sector) VALUES(?1, ?2, ?3)
             ON CONFLICT(ticker) DO UPDATE SET name=excluded.name, sector=excluded.sector",
        )?;
        for stock in stocks {
            stmt.execute(params![stock.ticker, stock.name, stock.sector])?;
        }
    }
    tx.commit()?;
    Ok(())
}

pub fn stocks(conn: &Connection) -> Result<Vec<Stock>> {
    let mut stmt = conn.prepare("SELECT ticker, name, sector FROM stocks ORDER BY ticker")?;
    let rows = stmt.query_map([], |row| {
        Ok(Stock {
            ticker: row.get(0)?,
            name: row.get(1)?,
            sector: row.get(2)?,
        })
    })?;
    rows.collect::<rusqlite::Result<Vec<_>>>()
        .map_err(Into::into)
}

pub fn latest_price_date(conn: &Connection, ticker: &str) -> Result<Option<String>> {
    Ok(conn.query_row(
        "SELECT MAX(date) FROM prices WHERE ticker=?1",
        [ticker],
        |row| row.get(0),
    )?)
}

pub fn insert_prices(conn: &mut Connection, ticker: &str, prices: &[Price]) -> Result<()> {
    let tx = conn.transaction()?;
    {
        let mut stmt = tx.prepare(
            "INSERT INTO prices(ticker, date, close) VALUES(?1, ?2, ?3)
             ON CONFLICT(ticker, date) DO UPDATE SET close=excluded.close",
        )?;
        for price in prices {
            stmt.execute(params![ticker, price.date, price.close])?;
        }
    }
    tx.commit()?;
    Ok(())
}

pub fn replace_prices(conn: &mut Connection, ticker: &str, prices: &[Price]) -> Result<()> {
    let tx = conn.transaction()?;
    tx.execute("DELETE FROM prices WHERE ticker=?1", [ticker])?;
    {
        let mut stmt = tx.prepare("INSERT INTO prices(ticker, date, close) VALUES(?1, ?2, ?3)")?;
        for price in prices {
            stmt.execute(params![ticker, price.date, price.close])?;
        }
    }
    tx.commit()?;
    Ok(())
}

pub fn delete_patterns_for_stock(conn: &Connection, ticker: &str) -> Result<()> {
    conn.execute("DELETE FROM pattern_windows WHERE ticker=?1", [ticker])?;
    Ok(())
}

pub fn prices(conn: &Connection, ticker: &str) -> Result<Vec<Price>> {
    let mut stmt = conn.prepare("SELECT date, close FROM prices WHERE ticker=?1 ORDER BY date")?;
    let rows = stmt.query_map([ticker], |row| {
        Ok(Price {
            date: row.get(0)?,
            close: row.get(1)?,
        })
    })?;
    rows.collect::<rusqlite::Result<Vec<_>>>()
        .map_err(Into::into)
}

pub fn put_pattern(
    conn: &Connection,
    ticker: &str,
    start: &str,
    max_val: f64,
    normalized: &[f64],
    target_norm: f64,
) -> Result<()> {
    conn.execute(
        "INSERT OR IGNORE INTO pattern_windows
         (ticker, window_start, max_val, normalized, target_norm) VALUES(?1, ?2, ?3, ?4, ?5)",
        params![
            ticker,
            start,
            max_val,
            serde_json::to_string(normalized)?,
            target_norm
        ],
    )?;
    Ok(())
}

pub fn latest_pattern_start(conn: &Connection, ticker: &str) -> Result<Option<String>> {
    Ok(conn.query_row(
        "SELECT MAX(window_start) FROM pattern_windows WHERE ticker=?1",
        [ticker],
        |row| row.get(0),
    )?)
}

pub fn patterns(conn: &Connection, ticker: &str) -> Result<Vec<(Vec<f64>, f64)>> {
    let mut stmt = conn.prepare(
        "SELECT normalized, target_norm FROM pattern_windows
         WHERE ticker=?1 ORDER BY window_start",
    )?;
    let rows = stmt.query_map([ticker], |row| {
        let serialized: String = row.get(0)?;
        let target: f64 = row.get(1)?;
        let values = serde_json::from_str(&serialized).map_err(|error| {
            rusqlite::Error::FromSqlConversionFailure(
                serialized.len(),
                rusqlite::types::Type::Text,
                Box::new(error),
            )
        })?;
        Ok((values, target))
    })?;
    rows.collect::<rusqlite::Result<Vec<_>>>()
        .map_err(Into::into)
}

pub fn store_forecasts(conn: &Connection, date: &str, forecasts: &[Forecast]) -> Result<()> {
    let tx = conn.unchecked_transaction()?;
    tx.execute("DELETE FROM forecasts", [])?;
    {
        let mut stmt = tx.prepare(
            "INSERT INTO forecasts(ticker, method, forecast_date, projected_price)
             VALUES(?1, ?2, ?3, ?4)
             ON CONFLICT(ticker, method) DO UPDATE SET
               forecast_date=excluded.forecast_date,
               projected_price=excluded.projected_price,
               computed_at=CURRENT_TIMESTAMP",
        )?;
        for forecast in forecasts {
            stmt.execute(params![
                forecast.ticker,
                forecast.method,
                date,
                forecast.projected_price
            ])?;
        }
    }
    tx.commit()?;
    Ok(())
}

pub fn forecasts(conn: &Connection) -> Result<Vec<Forecast>> {
    let mut stmt = conn.prepare(
        "SELECT f.ticker, s.name, f.method, f.projected_price
         FROM forecasts f JOIN stocks s USING(ticker)
         ORDER BY f.ticker, f.method",
    )?;
    let rows = stmt.query_map([], |row| {
        Ok(Forecast {
            ticker: row.get(0)?,
            name: row.get(1)?,
            method: row.get(2)?,
            projected_price: row.get(3)?,
        })
    })?;
    rows.collect::<rusqlite::Result<Vec<_>>>()
        .map_err(Into::into)
}

pub fn store_metrics(conn: &Connection, metrics: &[ErrorMetric]) -> Result<()> {
    let tx = conn.unchecked_transaction()?;
    {
        let mut stmt = tx.prepare(
            "INSERT INTO error_metrics
               (method, mean_abs_error, stddev_abs_error, hit_rate, pick_return, sample_count)
             VALUES(?1, ?2, ?3, ?4, ?5, ?6)
             ON CONFLICT(method) DO UPDATE SET
               mean_abs_error=excluded.mean_abs_error,
               stddev_abs_error=excluded.stddev_abs_error,
               hit_rate=excluded.hit_rate,
               pick_return=excluded.pick_return,
               sample_count=excluded.sample_count,
               computed_at=CURRENT_TIMESTAMP",
        )?;
        for metric in metrics {
            stmt.execute(params![
                metric.method,
                metric.mean_abs_error,
                metric.stddev_abs_error,
                metric.hit_rate,
                metric.pick_return,
                metric.sample_count
            ])?;
        }
    }
    tx.commit()?;
    Ok(())
}

pub fn metrics(conn: &Connection) -> Result<Vec<ErrorMetric>> {
    let mut stmt = conn.prepare(
        "SELECT method, mean_abs_error, stddev_abs_error, hit_rate, pick_return, sample_count
         FROM error_metrics ORDER BY mean_abs_error",
    )?;
    let rows = stmt.query_map([], |row| {
        Ok(ErrorMetric {
            method: row.get(0)?,
            mean_abs_error: row.get(1)?,
            stddev_abs_error: row.get(2)?,
            hit_rate: row.get(3)?,
            pick_return: row.get(4)?,
            sample_count: row.get::<_, usize>(5)?,
        })
    })?;
    rows.collect::<rusqlite::Result<Vec<_>>>()
        .map_err(Into::into)
}

pub fn save_model<T: Serialize>(
    conn: &Connection,
    method: &str,
    model: &T,
    trained_until: &str,
) -> Result<()> {
    conn.execute(
        "INSERT INTO model_weights(method, weights_json, trained_until) VALUES(?1, ?2, ?3)
         ON CONFLICT(method) DO UPDATE SET weights_json=excluded.weights_json,
           trained_until=excluded.trained_until, trained_at=CURRENT_TIMESTAMP",
        params![method, serde_json::to_string(model)?, trained_until],
    )?;
    Ok(())
}

pub fn load_model<T: for<'de> Deserialize<'de>>(
    conn: &Connection,
    method: &str,
) -> Result<Option<(T, String)>> {
    let mut stmt =
        conn.prepare("SELECT weights_json, trained_until FROM model_weights WHERE method=?1")?;
    let mut rows = stmt.query([method])?;
    let Some(row) = rows.next()? else {
        return Ok(None);
    };
    let json: String = row.get(0)?;
    let date: String = row.get(1)?;
    Ok(Some((serde_json::from_str(&json)?, date)))
}

/// Date of the oldest stored network's training run.
pub fn model_training_date(conn: &Connection) -> Result<Option<String>> {
    Ok(conn.query_row(
        "SELECT date(MIN(trained_at)) FROM model_weights",
        [],
        |row| row.get(0),
    )?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schema_persists_foreign_keyed_prices_and_patterns() {
        let mut conn = Connection::open_in_memory().unwrap();
        conn.pragma_update(None, "foreign_keys", "ON").unwrap();
        create_schema(&conn).unwrap();
        replace_stocks(
            &conn,
            &[Stock {
                ticker: "TEST".into(),
                name: "Test Co".into(),
                sector: "Test".into(),
            }],
        )
        .unwrap();
        insert_prices(
            &mut conn,
            "TEST",
            &[Price {
                date: "2025-01-02".into(),
                close: 10.0,
            }],
        )
        .unwrap();
        assert_eq!(prices(&conn, "TEST").unwrap()[0].close, 10.0);
    }

    #[test]
    fn schema_upgrade_replaces_older_metrics_table() {
        let conn = Connection::open_in_memory().unwrap();
        conn.execute_batch(
            "CREATE TABLE error_metrics (
                method TEXT PRIMARY KEY,
                mean_abs_error REAL NOT NULL,
                stddev_abs_error REAL NOT NULL,
                sample_count INTEGER NOT NULL
            );
            INSERT INTO error_metrics VALUES('linear', 5.0, 1.0, 3);
            PRAGMA user_version = 1;",
        )
        .unwrap();
        create_schema(&conn).unwrap();
        assert!(metrics(&conn).unwrap().is_empty());

        let metric = ErrorMetric {
            method: "linear".into(),
            mean_abs_error: 4.0,
            stddev_abs_error: 1.0,
            hit_rate: Some(51.0),
            pick_return: None,
            sample_count: 3,
        };
        store_metrics(&conn, &[metric]).unwrap();
        create_schema(&conn).unwrap();
        let stored = metrics(&conn).unwrap();
        assert_eq!(stored[0].hit_rate, Some(51.0));
        assert_eq!(stored[0].pick_return, None);

        conn.pragma_update(None, "user_version", 4).unwrap();
        create_schema(&conn).unwrap();
        assert!(metrics(&conn).unwrap().is_empty());
    }

    #[test]
    fn schema_upgrades_drop_older_networks() {
        let conn = Connection::open_in_memory().unwrap();
        conn.execute_batch(
            "CREATE TABLE model_weights (
                id INTEGER PRIMARY KEY CHECK(id = 1),
                weights_json TEXT NOT NULL,
                trained_until TEXT NOT NULL
            );
            INSERT INTO model_weights VALUES(1, '[1.0]', '2024-01-02');
            PRAGMA user_version = 2;",
        )
        .unwrap();
        create_schema(&conn).unwrap();
        assert!(load_model::<Vec<f64>>(&conn, "neural").unwrap().is_none());

        save_model(&conn, "neural", &[1.0], "2024-01-02").unwrap();
        save_model(&conn, "neural (returns)", &[2.0], "2024-01-03").unwrap();
        create_schema(&conn).unwrap();
        let (weights, trained_until) = load_model::<Vec<f64>>(&conn, "neural (returns)")
            .unwrap()
            .unwrap();
        assert_eq!(weights, [2.0]);
        assert_eq!(trained_until, "2024-01-03");
        assert!(model_training_date(&conn).unwrap().is_some());

        conn.pragma_update(None, "user_version", 3).unwrap();
        create_schema(&conn).unwrap();
        assert!(load_model::<Vec<f64>>(&conn, "neural").unwrap().is_none());
    }
}
