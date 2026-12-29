use crate::db::{self, ErrorMetric, Forecast};
use crate::forecast::{self, percent_change};
use anyhow::{Context, Result};
use rusqlite::Connection;
use std::collections::{BTreeMap, HashMap};
use std::path::Path;

const TEMPLATE: &str = include_str!("../templates/index.html");
const STYLESHEET: &str = include_str!("../templates/style.css");
/// Projection-table column order, matching the template header.
const METHODS: [&str; 5] = [
    forecast::LINEAR,
    forecast::QUADRATIC,
    forecast::PATTERN,
    forecast::NEURAL,
    forecast::NEURAL_RETURNS,
];

pub fn build(conn: &Connection, output_dir: &Path) -> Result<()> {
    let forecasts = db::forecasts(conn)?;
    if forecasts.is_empty() {
        anyhow::bail!("no forecasts are stored; run --update before building the site");
    }
    let metrics = db::metrics(conn)?;
    let latest_date: String =
        conn.query_row("SELECT MAX(date) FROM prices", [], |row| row.get(0))?;
    let current_prices = current_prices(conn)?;
    let stock_forecasts = group_forecasts(&forecasts);
    let all_method_picks = rising_picks(&stock_forecasts, &current_prices, &METHODS);
    let best_methods = metrics
        .iter()
        .map(|metric| metric.method.as_str())
        .filter(|method| METHODS.contains(method))
        .take(2)
        .collect::<Vec<_>>();
    let best_method_picks = rising_picks(&stock_forecasts, &current_prices, &best_methods);
    let mut body = String::new();
    for (ticker, data) in &stock_forecasts {
        let Some(current) = current_prices.get(ticker) else {
            continue;
        };
        let rise = METHODS
            .iter()
            .all(|method| data.get(*method).is_some_and(|price| price > current));
        let accurate_rise = !best_methods.is_empty()
            && best_methods
                .iter()
                .all(|method| data.get(*method).is_some_and(|price| price > current));
        let classes = match (rise, accurate_rise) {
            (true, true) => "pick-all pick-accurate",
            (true, false) => "pick-all",
            (false, true) => "pick-accurate",
            _ => "",
        };
        let record = forecasts.iter().find(|row| row.ticker == *ticker).unwrap();
        body.push_str(&format!(
            "<tr class=\"{classes}\"><td>{}</td><td>{}</td>",
            escape_html(ticker),
            escape_html(&record.name)
        ));
        body.push_str(&format!("<td data-value=\"{current}\">${current:.2}</td>"));
        for method in METHODS {
            match data.get(method) {
                Some(price) => {
                    let change = percent_change(*current, *price);
                    body.push_str(&format!("<td data-value=\"{change}\">{change:+.2}%</td>"));
                }
                None => body.push_str("<td>—</td>"),
            }
        }
        body.push_str("</tr>\n");
    }
    let metrics_html = render_metrics(&metrics);
    let all_picks_html = render_pick_list(&all_method_picks, &current_prices);
    let best_picks_html = render_pick_list(&best_method_picks, &current_prices);
    let html = TEMPLATE
        .replace("{{date}}", &escape_html(&latest_date))
        .replace("{{all_picks}}", &all_picks_html)
        .replace("{{best_picks}}", &best_picks_html)
        .replace("{{metrics}}", &metrics_html)
        .replace("{{stocks}}", &body);

    if output_dir.exists() {
        std::fs::remove_dir_all(output_dir)
            .with_context(|| format!("clearing old site at {}", output_dir.display()))?;
    }
    std::fs::create_dir_all(output_dir)
        .with_context(|| format!("creating site directory {}", output_dir.display()))?;
    std::fs::write(output_dir.join("index.html"), html)?;
    std::fs::write(output_dir.join("style.css"), STYLESHEET)?;
    Ok(())
}

fn group_forecasts(forecasts: &[Forecast]) -> BTreeMap<String, HashMap<&str, f64>> {
    let mut grouped = BTreeMap::new();
    for forecast in forecasts {
        grouped
            .entry(forecast.ticker.clone())
            .or_insert_with(HashMap::new)
            .insert(forecast.method.as_str(), forecast.projected_price);
    }
    grouped
}

fn current_prices(conn: &Connection) -> Result<HashMap<String, f64>> {
    let mut stmt = conn.prepare(
        "SELECT p.ticker, p.close FROM prices p
         JOIN (SELECT ticker, MAX(date) AS latest FROM prices GROUP BY ticker) last
         ON p.ticker=last.ticker AND p.date=last.latest",
    )?;
    let rows = stmt.query_map([], |row| {
        Ok((row.get::<_, String>(0)?, row.get::<_, f64>(1)?))
    })?;
    rows.collect::<rusqlite::Result<HashMap<_, _>>>()
        .map_err(Into::into)
}

fn rising_picks<'a>(
    forecasts: &'a BTreeMap<String, HashMap<&str, f64>>,
    current: &HashMap<String, f64>,
    methods: &[&str],
) -> Vec<&'a str> {
    forecasts
        .iter()
        .filter_map(|(ticker, projected)| {
            let price = current.get(ticker)?;
            (!methods.is_empty()
                && methods
                    .iter()
                    .all(|method| projected.get(*method).is_some_and(|value| value > price)))
            .then_some(ticker.as_str())
        })
        .collect()
}

fn render_pick_list(picks: &[&str], current: &HashMap<String, f64>) -> String {
    if picks.is_empty() {
        return "<li>No stocks met this signal.</li>".to_owned();
    }
    picks
        .iter()
        .map(|ticker| {
            format!(
                "<li><strong>{}</strong> — current ${:.2}</li>",
                escape_html(ticker),
                current.get(*ticker).copied().unwrap_or_default()
            )
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn render_metrics(metrics: &[ErrorMetric]) -> String {
    if metrics.is_empty() {
        return "<tr><td colspan=\"6\">Metrics are not available yet.</td></tr>".to_owned();
    }
    metrics
        .iter()
        .map(|metric| {
            let hit_rate = metric
                .hit_rate
                .map_or_else(|| "—".to_owned(), |rate| format!("{rate:.1}%"));
            let pick_return = metric
                .pick_return
                .map_or_else(|| "—".to_owned(), |change| format!("{change:+.2}%"));
            format!(
                "<tr><td>{}</td><td>{:.2} pp</td><td>{:.2} pp</td><td>{hit_rate}</td>\
                 <td>{pick_return}</td><td>{}</td></tr>",
                escape_html(&metric.method),
                metric.mean_abs_error,
                metric.stddev_abs_error,
                metric.sample_count
            )
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn escape_html(value: &str) -> String {
    value
        .replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::db::{Price, Stock};
    use rusqlite::Connection;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn build_renders_latest_forecasts_and_upside_signals() {
        let mut conn = Connection::open_in_memory().unwrap();
        db::create_schema(&conn).unwrap();
        db::replace_stocks(
            &conn,
            &[Stock {
                ticker: "TEST".into(),
                name: "Test Company".into(),
                sector: "Technology".into(),
            }],
        )
        .unwrap();
        db::insert_prices(
            &mut conn,
            "TEST",
            &[Price {
                date: "2025-01-02".into(),
                close: 100.0,
            }],
        )
        .unwrap();
        let forecasts: Vec<Forecast> = METHODS
            .iter()
            .map(|method| Forecast {
                ticker: "TEST".into(),
                name: "Test Company".into(),
                method: (*method).to_owned(),
                projected_price: 110.0,
            })
            .collect();
        db::store_forecasts(&conn, "2025-01-02", &forecasts).unwrap();
        db::store_metrics(
            &conn,
            &[
                ErrorMetric {
                    method: "no change".into(),
                    mean_abs_error: 0.9,
                    stddev_abs_error: 0.4,
                    hit_rate: None,
                    pick_return: Some(0.2),
                    sample_count: 10,
                },
                ErrorMetric {
                    method: "linear".into(),
                    mean_abs_error: 1.0,
                    stddev_abs_error: 0.5,
                    hit_rate: Some(52.5),
                    pick_return: Some(0.4),
                    sample_count: 10,
                },
            ],
        )
        .unwrap();

        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let output = std::env::temp_dir().join(format!("pimp-my-stock-site-{unique}"));
        build(&conn, &output).unwrap();
        let html = std::fs::read_to_string(output.join("index.html")).unwrap();
        // No change has the lowest error but is excluded from the lowest-error signal.
        assert!(html.contains("pick-all pick-accurate"));
        assert!(html.contains("<td data-value=\"100\">$100.00</td>"));
        assert!(html.contains("<td data-value=\"10\">+10.00%</td>"));
        assert!(!html.contains("$110.00"));
        assert!(html.contains("<td>0.40 pp</td><td>—</td><td>+0.20%</td>"));
        assert!(html.contains("<td>0.50 pp</td><td>52.5%</td><td>+0.40%</td>"));
        assert!(html.contains("Test Company"));
        assert!(html.contains("2025-01-02"));
        assert!(!html.contains("{{stocks}}"));
        std::fs::remove_dir_all(output).unwrap();
    }
}
