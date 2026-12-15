use crate::db::{self, Price, Stock};
use anyhow::{Context, Result, anyhow, bail};
use chrono::{NaiveDate, Utc};
use reqwest::blocking::Client;
use scraper::{Html, Selector};
use serde::Deserialize;
use std::time::Duration;
use std::{collections::HashMap, thread};

const CONSTITUENTS_URL: &str = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies";
const YAHOO_CHART_URL: &str = "https://query1.finance.yahoo.com/v8/finance/chart";

#[derive(Debug, Deserialize)]
struct ChartResponse {
    chart: ChartResult,
}

#[derive(Debug, Deserialize)]
struct ChartResult {
    result: Option<Vec<ChartData>>,
    error: Option<serde_json::Value>,
}

#[derive(Debug, Deserialize)]
struct ChartEvents {
    splits: Option<HashMap<String, SplitEvent>>,
}

#[derive(Debug, Deserialize)]
struct SplitEvent {
    numerator: f64,
    denominator: f64,
}

#[derive(Debug, Deserialize)]
struct ChartData {
    timestamp: Option<Vec<i64>>,
    indicators: Indicators,
    events: Option<ChartEvents>,
}

#[derive(Debug, Deserialize)]
struct Indicators {
    quote: Vec<Quote>,
}

#[derive(Debug, Deserialize)]
struct Quote {
    close: Vec<Option<f64>>,
}

fn client() -> Result<Client> {
    Ok(Client::builder()
        .user_agent("PimpMyStock/0.1 (daily public market-data dashboard)")
        .timeout(Duration::from_secs(30))
        .build()?)
}

pub fn fetch_constituents() -> Result<Vec<Stock>> {
    let response = client()?
        .get(CONSTITUENTS_URL)
        .send()
        .context("fetching S&P 500 constituents from Wikipedia")?
        .error_for_status()
        .context("Wikipedia returned an unsuccessful status")?
        .text()?;
    let document = Html::parse_document(&response);
    let row_selector = Selector::parse("table.wikitable tbody tr")
        .map_err(|error| anyhow!("invalid constituent table selector: {error}"))?;
    let cell_selector = Selector::parse("th, td")
        .map_err(|error| anyhow!("invalid table cell selector: {error}"))?;
    let rows = document.select(&row_selector);
    let mut stocks = Vec::new();
    for row in rows {
        let cells: Vec<String> = row
            .select(&cell_selector)
            .map(|cell| cell.text().collect::<String>().trim().to_owned())
            .collect();
        if cells.len() < 4 || cells[0].eq_ignore_ascii_case("symbol") {
            continue;
        }
        let ticker = cells[0].replace('.', "-");
        if ticker.is_empty() || cells[1].is_empty() {
            continue;
        }
        stocks.push(Stock {
            ticker,
            name: cells[1].clone(),
            sector: cells[2].clone(),
        });
    }
    if stocks.len() < 400 {
        bail!(
            "constituent page contained only {} usable companies; refusing to initialize partial data",
            stocks.len()
        );
    }
    Ok(stocks)
}

struct PriceResponse {
    prices: Vec<Price>,
    contains_split: bool,
}

pub fn update_prices(conn: &mut rusqlite::Connection) -> Result<bool> {
    let stocks = db::stocks(conn)?;
    if stocks.is_empty() {
        bail!("no stocks are configured; run --init first");
    }
    let client = client()?;
    let today = Utc::now().date_naive();
    let mut updated = 0usize;
    let mut any_splits = false;
    for stock in stocks {
        let since = db::latest_price_date(conn, &stock.ticker)?;
        let start = since
            .as_deref()
            .map(|date| {
                NaiveDate::parse_from_str(date, "%Y-%m-%d")
                    .with_context(|| format!("invalid stored price date {date}"))
                    .map(|date| date.succ_opt().unwrap_or(date))
            })
            .transpose()?;
        if start.is_some_and(|date| date > today) {
            continue;
        }
        let response = fetch_prices(&client, &stock.ticker, start, today)?;
        if response.prices.is_empty() && !(response.contains_split && start.is_some()) {
            continue;
        }
        let mut count = response.prices.len();
        if response.contains_split && start.is_some() {
            let complete_history = fetch_prices(&client, &stock.ticker, None, today)?;
            if complete_history.prices.is_empty() {
                bail!(
                    "Yahoo Finance returned no full history after reporting a split for {}",
                    stock.ticker
                );
            }
            count = complete_history.prices.len();
            db::replace_prices(conn, &stock.ticker, &complete_history.prices).with_context(
                || format!("reloading split-adjusted history for {}", stock.ticker),
            )?;
            db::delete_patterns_for_stock(conn, &stock.ticker)?;
            any_splits = true;
            println!(
                "{}: refreshed full history after a stock split ({} rows)",
                stock.ticker,
                complete_history.prices.len()
            );
        } else {
            db::insert_prices(conn, &stock.ticker, &response.prices)
                .with_context(|| format!("storing prices for {}", stock.ticker))?;
            println!("{}: stored {count} price rows", stock.ticker);
        }
        updated += count;
    }
    println!("Stored {updated} new or refreshed price rows.");
    Ok(any_splits)
}

fn fetch_prices(
    client: &Client,
    ticker: &str,
    start: Option<NaiveDate>,
    today: NaiveDate,
) -> Result<PriceResponse> {
    let start_epoch = start
        .and_then(|date| date.and_hms_opt(0, 0, 0))
        .map(|datetime| datetime.and_utc().timestamp())
        .unwrap_or(0);
    let end_epoch = today
        .succ_opt()
        .and_then(|date| date.and_hms_opt(0, 0, 0))
        .map(|datetime| datetime.and_utc().timestamp())
        .ok_or_else(|| anyhow!("could not calculate price request end date"))?;
    let url = format!("{YAHOO_CHART_URL}/{ticker}");
    let query = [
        ("period1", start_epoch.to_string()),
        ("period2", end_epoch.to_string()),
        ("interval", "1d".to_owned()),
        ("events", "div,splits".to_owned()),
    ];
    let mut successful_response = None;
    for attempt in 0..3 {
        match client.get(&url).query(&query).send() {
            Ok(response) if response.status().is_success() => {
                successful_response = Some(response);
                break;
            }
            Ok(response)
                if response.status().as_u16() == 429 || response.status().is_server_error() =>
            {
                if attempt == 2 {
                    let error = response
                        .error_for_status()
                        .err()
                        .context("expected an unsuccessful Yahoo Finance status")?;
                    return Err(error)
                        .with_context(|| format!("fetching Yahoo Finance history for {ticker}"));
                }
            }
            Ok(response) => {
                let error = response
                    .error_for_status()
                    .err()
                    .context("expected an unsuccessful Yahoo Finance status")?;
                return Err(error)
                    .with_context(|| format!("fetching Yahoo Finance history for {ticker}"));
            }
            Err(error) if attempt == 2 => {
                return Err(error)
                    .with_context(|| format!("requesting Yahoo Finance history for {ticker}"));
            }
            Err(_) => {}
        }
        thread::sleep(Duration::from_secs(1 << attempt));
    }
    let response: ChartResponse = successful_response
        .context("Yahoo Finance request retries ended without a response")?
        .json()
        .with_context(|| format!("decoding Yahoo Finance history for {ticker}"))?;
    let result = response.chart.result.and_then(|mut results| {
        if results.is_empty() {
            None
        } else {
            Some(results.remove(0))
        }
    });
    let Some(result) = result else {
        if let Some(error) = response.chart.error {
            bail!("Yahoo Finance has no price history for {ticker}: {error}");
        }
        return Ok(PriceResponse {
            prices: Vec::new(),
            contains_split: false,
        });
    };
    let contains_split = result
        .events
        .and_then(|events| events.splits)
        .is_some_and(|splits| {
            splits
                .values()
                .any(|split| split.numerator > 0.0 && split.denominator > 0.0)
        });
    let timestamps = result.timestamp.unwrap_or_default();
    let Some(quote) = result.indicators.quote.first() else {
        return Ok(PriceResponse {
            prices: Vec::new(),
            contains_split,
        });
    };
    let mut prices = Vec::new();
    for (index, timestamp) in timestamps.iter().enumerate() {
        let date = chrono::DateTime::from_timestamp(*timestamp, 0)
            .map(|time| time.date_naive())
            .ok_or_else(|| anyhow!("invalid price timestamp for {ticker}"))?;
        if start.is_some_and(|start| date < start) || date > today {
            continue;
        }
        let close = quote.close.get(index).copied().flatten();
        if let Some(close) = close.filter(|value| value.is_finite() && *value > 0.0) {
            prices.push(Price {
                date: date.format("%Y-%m-%d").to_string(),
                close,
            });
        }
    }
    Ok(PriceResponse {
        prices,
        contains_split,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_split_events_from_yahoo_chart_results() {
        let response: ChartResponse = serde_json::from_str(
            r#"{
                "chart": {
                    "result": [{
                        "timestamp": [1735689600],
                        "indicators": {"quote": [{"close": [25.0]}]},
                        "events": {"splits": {
                            "1735689600": {
                                "numerator": 4,
                                "denominator": 1,
                                "splitRatio": "4:1"
                            },
                            "1735689601": {
                                "numerator": 1398.0,
                                "denominator": 1000.0,
                                "splitRatio": "1398:1000"
                            }
                        }}
                    }],
                    "error": null
                }
            }"#,
        )
        .unwrap();
        let splits = response
            .chart
            .result
            .unwrap()
            .into_iter()
            .next()
            .unwrap()
            .events
            .unwrap()
            .splits
            .unwrap();
        let event = &splits["1735689600"];
        assert_eq!((event.numerator, event.denominator), (4.0, 1.0));
        let fractional_event = &splits["1735689601"];
        assert_eq!(
            (fractional_event.numerator, fractional_event.denominator),
            (1398.0, 1000.0)
        );
    }
}
