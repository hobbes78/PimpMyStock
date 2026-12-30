use crate::db::{self, ErrorMetric, Forecast, Price};
use anyhow::{Context, Result, bail};
use chrono::NaiveDate;
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rusqlite::Connection;
use serde::{Deserialize, Serialize};
use std::io::{self, Write};
use std::time::{Duration, Instant};

const WINDOW: usize = 21;
const AHEAD: usize = 5;
pub const LINEAR: &str = "linear";
pub const QUADRATIC: &str = "quadratic";
pub const PATTERN: &str = "pattern";
pub const NEURAL: &str = "neural";
pub const NEURAL_RETURNS: &str = "neural (returns)";
const NO_CHANGE: &str = "no change";
const NETWORKS: [(&str, Encoding); 2] = [
    (NEURAL, Encoding::PriceLevels),
    (NEURAL_RETURNS, Encoding::DailyReturns),
];

/// How a network reads a window of closes and what it predicts.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
enum Encoding {
    PriceLevels,
    /// Percent inputs and a fractional target keep magnitudes close to `PriceLevels`.
    DailyReturns,
}

impl Encoding {
    fn input_len(self) -> usize {
        match self {
            Self::PriceLevels => WINDOW,
            Self::DailyReturns => WINDOW - 1,
        }
    }

    fn input(self, closes: &[f64]) -> Vec<f64> {
        match self {
            Self::PriceLevels => {
                let high = window_high(closes);
                closes.iter().map(|close| close / high).collect()
            }
            Self::DailyReturns => closes
                .windows(2)
                .map(|pair| percent_change(pair[0], pair[1]))
                .collect(),
        }
    }

    fn target(self, closes: &[f64], future_close: f64) -> f64 {
        match self {
            Self::PriceLevels => future_close / window_high(closes),
            Self::DailyReturns => future_close / closes[closes.len() - 1] - 1.0,
        }
    }

    fn projected_price(self, closes: &[f64], output: f64) -> f64 {
        match self {
            Self::PriceLevels => output * window_high(closes),
            Self::DailyReturns => closes[closes.len() - 1] * (1.0 + output),
        }
    }
}

fn window_high(closes: &[f64]) -> f64 {
    closes.iter().copied().fold(f64::MIN, f64::max)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Network {
    encoding: Encoding,
    input_hidden: Vec<Vec<f64>>,
    hidden_bias: Vec<f64>,
    hidden_output: Vec<Vec<f64>>,
    output_hidden: Vec<f64>,
    output_hidden_bias: Vec<f64>,
    output_bias: f64,
}

impl Network {
    fn new(encoding: Encoding) -> Self {
        let mut rng = StdRng::seed_from_u64(0x50534d53544f434b);
        let input_hidden = (0..16)
            .map(|_| {
                (0..encoding.input_len())
                    .map(|_| rand::Rng::random_range(&mut rng, -0.15..0.15))
                    .collect()
            })
            .collect();
        let hidden_output = (0..8)
            .map(|_| {
                (0..16)
                    .map(|_| rand::Rng::random_range(&mut rng, -0.15..0.15))
                    .collect()
            })
            .collect();
        Self {
            encoding,
            input_hidden,
            hidden_bias: vec![0.0; 16],
            hidden_output,
            output_hidden: (0..8)
                .map(|_| rand::Rng::random_range(&mut rng, -0.15..0.15))
                .collect(),
            output_hidden_bias: vec![0.0; 8],
            output_bias: 0.0,
        }
    }

    fn forecast(&self, closes: &[f64]) -> f64 {
        let output = self.predict(&self.encoding.input(closes));
        self.encoding.projected_price(closes, output)
    }

    fn predict(&self, input: &[f64]) -> f64 {
        let first: Vec<f64> = self
            .input_hidden
            .iter()
            .zip(&self.hidden_bias)
            .map(|(weights, bias)| {
                (weights.iter().zip(input).map(|(w, x)| w * x).sum::<f64>() + bias).tanh()
            })
            .collect();
        let second: Vec<f64> = self
            .hidden_output
            .iter()
            .zip(&self.output_hidden_bias)
            .map(|(weights, bias)| {
                (weights.iter().zip(&first).map(|(w, x)| w * x).sum::<f64>() + bias).tanh()
            })
            .collect();
        self.output_bias
            + second
                .iter()
                .zip(&self.output_hidden)
                .map(|(activation, weight)| activation * weight)
                .sum::<f64>()
    }

    fn train_one(&mut self, input: &[f64], target: f64, learning_rate: f64) {
        let first_pre: Vec<f64> = self
            .input_hidden
            .iter()
            .zip(&self.hidden_bias)
            .map(|(weights, bias)| {
                weights.iter().zip(input).map(|(w, x)| w * x).sum::<f64>() + bias
            })
            .collect();
        let first: Vec<f64> = first_pre.iter().map(|value| value.tanh()).collect();
        let second_pre: Vec<f64> = self
            .hidden_output
            .iter()
            .zip(&self.output_hidden_bias)
            .map(|(weights, bias)| {
                weights.iter().zip(&first).map(|(w, x)| w * x).sum::<f64>() + bias
            })
            .collect();
        let second: Vec<f64> = second_pre.iter().map(|value| value.tanh()).collect();
        let prediction = self.output_bias
            + second
                .iter()
                .zip(&self.output_hidden)
                .map(|(activation, weight)| activation * weight)
                .sum::<f64>();
        // Gradient of absolute error: the sign of the miss, not its size.
        let output_delta = (prediction - target).signum();
        let second_delta: Vec<f64> = second
            .iter()
            .zip(&self.output_hidden)
            .map(|(activation, weight)| output_delta * weight * (1.0 - activation * activation))
            .collect();
        let first_delta: Vec<f64> = (0..first.len())
            .map(|index| {
                let propagated: f64 = self
                    .hidden_output
                    .iter()
                    .zip(&second_delta)
                    .map(|(weights, delta)| weights[index] * delta)
                    .sum();
                propagated * (1.0 - first[index] * first[index])
            })
            .collect();

        for (weight, activation) in self.output_hidden.iter_mut().zip(&second) {
            *weight -= learning_rate * output_delta * activation;
        }
        for (weights, delta) in self.hidden_output.iter_mut().zip(&second_delta) {
            for (weight, activation) in weights.iter_mut().zip(&first) {
                *weight -= learning_rate * delta * activation;
            }
        }
        for (bias, delta) in self.output_hidden_bias.iter_mut().zip(&second_delta) {
            *bias -= learning_rate * delta;
        }
        for (weights, delta) in self.input_hidden.iter_mut().zip(&first_delta) {
            for (weight, value) in weights.iter_mut().zip(input) {
                *weight -= learning_rate * delta * value;
            }
        }
        for (bias, delta) in self.hidden_bias.iter_mut().zip(&first_delta) {
            *bias -= learning_rate * delta;
        }
        self.output_bias -= learning_rate * output_delta;
    }
}

pub fn refresh_patterns(conn: &Connection) -> Result<()> {
    refresh_patterns_with_progress(
        conn,
        Duration::from_secs(10),
        Instant::now(),
        &mut io::stdout().lock(),
    )
}

fn refresh_patterns_with_progress(
    conn: &Connection,
    interval: Duration,
    mut last_report: Instant,
    output: &mut impl Write,
) -> Result<()> {
    let stocks = db::stocks(conn)?;
    let mut processed_windows = 0usize;
    for (index, stock) in stocks.iter().enumerate() {
        let mut report = |processed_windows| -> Result<()> {
            if last_report.elapsed() >= interval {
                writeln!(
                    output,
                    "Refreshing patterns: stock {}/{} ({}), {} windows processed",
                    index + 1,
                    stocks.len(),
                    stock.ticker,
                    processed_windows
                )?;
                output.flush()?;
                last_report = Instant::now();
            }
            Ok(())
        };
        report(processed_windows)?;
        let prices = db::prices(conn, &stock.ticker)?;
        report(processed_windows)?;
        if prices.len() < WINDOW + AHEAD {
            continue;
        }
        let next_start = db::latest_pattern_start(conn, &stock.ticker)?
            .and_then(|date| prices.iter().position(|price| price.date == date))
            .map_or(0, |index| index + 1);
        report(processed_windows)?;
        for start in next_start..=prices.len() - WINDOW - AHEAD {
            let window = &prices[start..start + WINDOW];
            let max_val = window
                .iter()
                .map(|price| price.close)
                .fold(f64::MIN, f64::max);
            let normalized: Vec<f64> = window.iter().map(|price| price.close / max_val).collect();
            let target_norm = prices[start + WINDOW + AHEAD - 1].close / max_val;
            db::put_pattern(
                conn,
                &stock.ticker,
                &prices[start].date,
                max_val,
                &normalized,
                target_norm,
            )?;
            processed_windows += 1;
            report(processed_windows)?;
        }
    }
    Ok(())
}

pub fn model_needs_training(conn: &Connection) -> Result<bool> {
    for (method, _) in NETWORKS {
        if db::load_model::<Network>(conn, method)?.is_none() {
            return Ok(true);
        }
    }
    if db::metrics(conn)?.is_empty() {
        return Ok(true);
    }
    let Some(training_date) = db::model_training_date(conn)? else {
        return Ok(true);
    };
    let latest: Option<String> =
        conn.query_row("SELECT MAX(date) FROM prices", [], |row| row.get(0))?;
    let Some(latest) = latest else {
        return Ok(true);
    };
    let trained = NaiveDate::parse_from_str(&training_date, "%Y-%m-%d")
        .with_context(|| format!("invalid network training date {training_date}"))?;
    let latest = NaiveDate::parse_from_str(&latest, "%Y-%m-%d")
        .with_context(|| format!("invalid latest price date {latest}"))?;
    Ok((latest - trained).num_days() >= 30)
}

pub fn train_model(conn: &Connection) -> Result<()> {
    let series = load_series(conn)?;
    let all_dates: Vec<String> = series
        .iter()
        .flat_map(|(_, prices)| prices.iter().map(|price| price.date.clone()))
        .collect();
    let mut sorted_dates = all_dates;
    sorted_dates.sort();
    sorted_dates.dedup();
    if sorted_dates.len() < 30 {
        bail!("at least 30 distinct trading dates are required to train the neural network");
    }
    let cutoff_index = (sorted_dates.len() * 4 / 5)
        .max(1)
        .min(sorted_dates.len() - 1);
    let cutoff = &sorted_dates[cutoff_index];
    let span = WINDOW + AHEAD;
    let mut windows: Vec<&[Price]> = series
        .iter()
        .flat_map(|(_, prices)| prices.windows(span))
        .filter(|window| window[span - 1].date <= *cutoff)
        .collect();
    if windows.len() < 20 {
        bail!("not enough historical training windows; at least 20 are required");
    }
    windows.sort_by(|left, right| left[span - 1].date.cmp(&right[span - 1].date));
    if windows.len() > 20_000 {
        let stride = windows.len().div_ceil(20_000);
        windows = windows.into_iter().step_by(stride).collect();
    }
    let mut networks = Vec::new();
    for (method, encoding) in NETWORKS {
        let network = train_network(encoding, &windows);
        db::save_model(conn, method, &network, cutoff)?;
        networks.push((method, network));
    }
    calculate_metrics(conn, &series, &networks, cutoff)?;
    println!(
        "Trained {} neural networks on {} historical windows through {cutoff}.",
        networks.len(),
        windows.len()
    );
    Ok(())
}

pub fn calculate_and_store(conn: &Connection) -> Result<()> {
    let networks = NETWORKS
        .iter()
        .map(|(method, _)| {
            let (network, _) = db::load_model::<Network>(conn, method)?
                .with_context(|| format!("{method} network is not trained; run --train"))?;
            Ok((*method, network))
        })
        .collect::<Result<Vec<_>>>()?;
    let mut forecasts = Vec::new();
    for stock in db::stocks(conn)? {
        let prices = db::prices(conn, &stock.ticker)?;
        if prices.len() < WINDOW {
            continue;
        }
        let window = &prices[prices.len() - WINDOW..];
        let values: Vec<f64> = window.iter().map(|price| price.close).collect();
        let max_val = values.iter().copied().fold(f64::MIN, f64::max);
        let normalized: Vec<f64> = values.iter().map(|value| value / max_val).collect();
        let current_price = *values.last().unwrap();
        let patterns = db::patterns(conn, &stock.ticker)?;
        let methods = [
            (LINEAR, linear_forecast(&values)),
            (QUADRATIC, quadratic_forecast(&values)),
            (
                PATTERN,
                pattern_forecast(&normalized, max_val, &patterns).unwrap_or(f64::NAN),
            ),
        ]
        .into_iter()
        .chain(
            networks
                .iter()
                .map(|(method, network)| (*method, network.forecast(&values))),
        );
        for (method, projected_price) in methods {
            if projected_price.is_finite() && projected_price > 0.0 {
                forecasts.push(Forecast {
                    ticker: stock.ticker.clone(),
                    name: stock.name.clone(),
                    method: method.to_owned(),
                    projected_price,
                });
            }
        }
        if !current_price.is_finite() {
            bail!("non-finite current price encountered for {}", stock.ticker);
        }
    }
    if forecasts.is_empty() {
        bail!("no stocks have at least 21 stored trading-day prices");
    }
    let date = conn.query_row("SELECT MAX(date) FROM prices", [], |row| {
        row.get::<_, String>(0)
    })?;
    db::store_forecasts(conn, &date, &forecasts)?;
    Ok(())
}

fn load_series(conn: &Connection) -> Result<Vec<(String, Vec<Price>)>> {
    db::stocks(conn)?
        .into_iter()
        .map(|stock| Ok((stock.ticker.clone(), db::prices(conn, &stock.ticker)?)))
        .collect()
}

fn train_network(encoding: Encoding, windows: &[&[Price]]) -> Network {
    let span = WINDOW + AHEAD;
    let mut examples: Vec<(Vec<f64>, f64)> = windows
        .iter()
        .map(|window| {
            let closes: Vec<f64> = window[..WINDOW].iter().map(|price| price.close).collect();
            let target = encoding.target(&closes, window[span - 1].close);
            (encoding.input(&closes), target)
        })
        .collect();
    let mut network = Network::new(encoding);
    let mut rng = StdRng::seed_from_u64(0x4e455552414c);
    let mut learning_rate = 0.002;
    for _ in 0..8 {
        examples.shuffle(&mut rng);
        for (input, target) in &examples {
            network.train_one(input, *target, learning_rate);
        }
        // Sign-sized steps don't shrink near the target, so the rate must decay to settle.
        learning_rate /= 2.0;
    }
    network
}

fn linear_forecast(values: &[f64]) -> f64 {
    let n = values.len() as f64;
    let mean_x = (n - 1.0) / 2.0;
    let mean_y = values.iter().sum::<f64>() / n;
    let numerator: f64 = values
        .iter()
        .enumerate()
        .map(|(index, value)| (index as f64 - mean_x) * (value - mean_y))
        .sum();
    let denominator: f64 = (0..values.len())
        .map(|index| (index as f64 - mean_x).powi(2))
        .sum();
    let slope = numerator / denominator;
    mean_y + slope * (values.len() as f64 + (AHEAD - 1) as f64 - mean_x)
}

fn quadratic_forecast(values: &[f64]) -> f64 {
    let n = values.len() as f64;
    let sx = (0..values.len()).map(|x| x as f64).sum::<f64>();
    let sx2 = (0..values.len()).map(|x| (x as f64).powi(2)).sum::<f64>();
    let sx3 = (0..values.len()).map(|x| (x as f64).powi(3)).sum::<f64>();
    let sx4 = (0..values.len()).map(|x| (x as f64).powi(4)).sum::<f64>();
    let sy = values.iter().sum::<f64>();
    let sxy = values
        .iter()
        .enumerate()
        .map(|(x, y)| x as f64 * y)
        .sum::<f64>();
    let sx2y = values
        .iter()
        .enumerate()
        .map(|(x, y)| (x as f64).powi(2) * y)
        .sum::<f64>();
    let coefficients = solve_3x3(
        [[sx4, sx3, sx2], [sx3, sx2, sx], [sx2, sx, n]],
        [sx2y, sxy, sy],
    );
    let x = values.len() as f64 + (AHEAD - 1) as f64;
    coefficients[0] * x * x + coefficients[1] * x + coefficients[2]
}

fn solve_3x3(mut matrix: [[f64; 3]; 3], mut result: [f64; 3]) -> [f64; 3] {
    for pivot in 0..3 {
        let best = (pivot..3)
            .max_by(|left, right| {
                matrix[*left][pivot]
                    .abs()
                    .total_cmp(&matrix[*right][pivot].abs())
            })
            .unwrap_or(pivot);
        matrix.swap(pivot, best);
        result.swap(pivot, best);
        if matrix[pivot][pivot].abs() < 1e-12 {
            return [0.0, 0.0, result.iter().sum::<f64>() / 3.0];
        }
        let divisor = matrix[pivot][pivot];
        for value in matrix[pivot].iter_mut().skip(pivot) {
            *value /= divisor;
        }
        result[pivot] /= divisor;
        for row in 0..3 {
            if row == pivot {
                continue;
            }
            let factor = matrix[row][pivot];
            for column in pivot..3 {
                matrix[row][column] -= factor * matrix[pivot][column];
            }
            result[row] -= factor * result[pivot];
        }
    }
    result
}

fn pattern_forecast(normalized: &[f64], max_val: f64, patterns: &[(Vec<f64>, f64)]) -> Option<f64> {
    if patterns.is_empty() {
        return None;
    }
    let mut distances: Vec<(f64, f64)> = patterns
        .iter()
        .filter(|(window, _)| window.len() == normalized.len())
        .map(|(window, target)| {
            let distance = normalized
                .iter()
                .zip(window)
                .map(|(current, historical)| (current - historical).abs())
                .sum();
            (distance, *target)
        })
        .collect();
    distances.sort_by(|left, right| left.0.total_cmp(&right.0));
    let count = distances.len().min(10);
    if count == 0 {
        return None;
    }
    Some(
        distances
            .iter()
            .take(count)
            .map(|(_, target)| target)
            .sum::<f64>()
            / count as f64
            * max_val,
    )
}

fn calculate_metrics(
    conn: &Connection,
    series: &[(String, Vec<Price>)],
    networks: &[(&str, Network)],
    cutoff: &str,
) -> Result<()> {
    let methods: Vec<&str> = [LINEAR, QUADRATIC, PATTERN]
        .into_iter()
        .chain(networks.iter().map(|(method, _)| *method))
        .collect();
    let mut samples: Vec<Vec<(f64, f64)>> = methods.iter().map(|_| Vec::new()).collect();
    let mut actual_changes = Vec::new();
    for (_, prices) in series {
        if prices.len() < WINDOW + AHEAD {
            continue;
        }
        let first = (0..=prices.len() - WINDOW - AHEAD)
            .find(|start| prices[start + WINDOW + AHEAD - 1].date.as_str() > cutoff);
        let Some(first) = first else {
            continue;
        };
        let end = prices.len() - WINDOW - AHEAD;
        // Every non-overlapping period, so a few market-wide weeks can't dominate the scores.
        for start in (first..=end).step_by(AHEAD) {
            let values: Vec<f64> = prices[start..start + WINDOW]
                .iter()
                .map(|price| price.close)
                .collect();
            let last_close = values[WINDOW - 1];
            let target = prices[start + WINDOW + AHEAD - 1].close;
            let actual_change = percent_change(last_close, target);
            actual_changes.push(actual_change);
            let known_through = start + WINDOW - 1;
            let pattern = historical_pattern_at(prices, start, known_through);
            let predictions = [
                linear_forecast(&values),
                quadratic_forecast(&values),
                pattern.unwrap_or(f64::NAN),
            ]
            .into_iter()
            .chain(
                networks
                    .iter()
                    .map(|(_, network)| network.forecast(&values)),
            );
            for (index, prediction) in predictions.enumerate() {
                if prediction.is_finite() && prediction > 0.0 {
                    let projected_change = percent_change(last_close, prediction);
                    samples[index].push((projected_change, actual_change));
                }
            }
        }
    }
    let mut metrics = Vec::new();
    let no_change: Vec<(f64, f64)> = actual_changes.iter().map(|&actual| (0.0, actual)).collect();
    if let Some(baseline) = summarize_backtest(NO_CHANGE, &no_change) {
        // No change never projects a rise, so its pick return is the all-sample average.
        metrics.push(ErrorMetric {
            hit_rate: None,
            pick_return: average(&actual_changes),
            ..baseline
        });
    }
    metrics.extend(
        methods
            .iter()
            .zip(&samples)
            .filter_map(|(method, method_samples)| summarize_backtest(method, method_samples)),
    );
    db::store_metrics(conn, &metrics)?;
    Ok(())
}

pub fn percent_change(from: f64, to: f64) -> f64 {
    (to - from) / from * 100.0
}

fn historical_pattern_at(prices: &[Price], start: usize, known_through: usize) -> Option<f64> {
    let earliest = start.saturating_sub(252);
    let current_window = &prices[start..start + WINDOW];
    let current_max = current_window
        .iter()
        .map(|price| price.close)
        .fold(f64::MIN, f64::max);
    let mut candidates: Vec<(f64, f64)> = (earliest..start)
        .filter(|candidate| candidate + WINDOW + AHEAD - 1 <= known_through)
        .map(|candidate| {
            let historical = &prices[candidate..candidate + WINDOW];
            let max_val = historical
                .iter()
                .map(|price| price.close)
                .fold(f64::MIN, f64::max);
            let distance: f64 = current_window
                .iter()
                .zip(historical)
                .map(|(current, previous)| {
                    (current.close / current_max - previous.close / max_val).abs()
                })
                .sum();
            let target = prices[candidate + WINDOW + AHEAD - 1].close / max_val;
            (distance, target)
        })
        .collect();
    candidates.sort_by(|left, right| left.0.total_cmp(&right.0));
    let count = candidates.len().min(10);
    (count > 0).then(|| {
        candidates
            .iter()
            .take(count)
            .map(|(_, target)| target)
            .sum::<f64>()
            / count as f64
            * current_max
    })
}

fn summarize_backtest(method: &str, samples: &[(f64, f64)]) -> Option<ErrorMetric> {
    let errors: Vec<f64> = samples
        .iter()
        .map(|(projected, actual)| (projected - actual).abs())
        .collect();
    let mean = average(&errors)?;
    let variance = errors
        .iter()
        .map(|error| (error - mean).powi(2))
        .sum::<f64>()
        / errors.len() as f64;
    let hits = samples
        .iter()
        .filter(|(projected, actual)| (*projected > 0.0) == (*actual > 0.0))
        .count();
    let picked: Vec<f64> = samples
        .iter()
        .filter(|(projected, _)| *projected > 0.0)
        .map(|(_, actual)| *actual)
        .collect();
    Some(ErrorMetric {
        method: method.to_owned(),
        mean_abs_error: mean,
        stddev_abs_error: variance.sqrt(),
        hit_rate: Some(hits as f64 / samples.len() as f64 * 100.0),
        pick_return: average(&picked),
        sample_count: samples.len(),
    })
}

fn average(values: &[f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    Some(values.iter().sum::<f64>() / values.len() as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pattern_progress_reports_at_interval_and_during_window_processing() {
        let mut conn = Connection::open_in_memory().unwrap();
        db::create_schema(&conn).unwrap();
        db::replace_stocks(
            &conn,
            &[db::Stock {
                ticker: "TEST".into(),
                name: "Test".into(),
                sector: String::new(),
            }],
        )
        .unwrap();
        let prices: Vec<_> = (0..WINDOW + AHEAD + 1)
            .map(|index| Price {
                date: format!("{index:04}"),
                close: 100.0 + index as f64,
            })
            .collect();
        db::insert_prices(&mut conn, "TEST", &prices).unwrap();

        let mut output = Vec::new();
        refresh_patterns_with_progress(&conn, Duration::ZERO, Instant::now(), &mut output).unwrap();
        let text = String::from_utf8(output).unwrap();
        assert!(text.contains("stock 1/1 (TEST), 1 windows processed"));
        assert!(text.contains("stock 1/1 (TEST), 2 windows processed"));
        assert_eq!(db::patterns(&conn, "TEST").unwrap().len(), 2);

        let mut output = Vec::new();
        refresh_patterns_with_progress(
            &conn,
            Duration::from_secs(10),
            Instant::now() - Duration::from_secs(5),
            &mut output,
        )
        .unwrap();
        assert!(output.is_empty());

        refresh_patterns_with_progress(
            &conn,
            Duration::from_secs(10),
            Instant::now() - Duration::from_secs(10),
            &mut output,
        )
        .unwrap();
        assert!(
            String::from_utf8(output)
                .unwrap()
                .contains("stock 1/1 (TEST), 0 windows processed")
        );
        assert_eq!(db::patterns(&conn, "TEST").unwrap().len(), 2);
    }

    #[test]
    fn regression_methods_project_constant_series_without_drift() {
        let values = vec![42.0; WINDOW];
        assert!((linear_forecast(&values) - 42.0).abs() < 1e-8);
        assert!((quadratic_forecast(&values) - 42.0).abs() < 1e-6);
    }

    #[test]
    fn regression_methods_evaluate_five_sessions_after_the_window() {
        let linear: Vec<f64> = (0..WINDOW).map(|x| 2.0 * x as f64 + 3.0).collect();
        let quadratic: Vec<f64> = (0..WINDOW)
            .map(|x| (x as f64).powi(2) + 2.0 * x as f64 + 1.0)
            .collect();
        assert!((linear_forecast(&linear) - 53.0).abs() < 1e-8);
        assert!((quadratic_forecast(&quadratic) - 676.0).abs() < 1e-6);
    }

    #[test]
    fn matching_uses_ten_nearest_and_scales_to_current_prices() {
        let input = vec![1.0; WINDOW];
        let patterns: Vec<(Vec<f64>, f64)> = (0..12)
            .map(|index| (vec![1.0; WINDOW], index as f64))
            .collect();
        assert_eq!(pattern_forecast(&input, 100.0, &patterns), Some(450.0));
    }

    #[test]
    fn networks_forecast_finite_prices() {
        for (_, encoding) in NETWORKS {
            let price = Network::new(encoding).forecast(&[100.0; WINDOW]);
            assert!(price.is_finite());
        }
    }

    #[test]
    fn encodings_decode_their_own_targets() {
        let closes: Vec<f64> = (0..WINDOW)
            .map(|index| 50.0 + (index as f64 * 0.9).sin() * 4.0)
            .collect();
        for (_, encoding) in NETWORKS {
            assert_eq!(encoding.input(&closes).len(), encoding.input_len());
            let target = encoding.target(&closes, 57.5);
            assert!((encoding.projected_price(&closes, target) - 57.5).abs() < 1e-9);
        }
    }

    #[test]
    fn daily_returns_encoding_uses_percent_inputs_and_fractional_target() {
        let closes = [100.0, 110.0, 99.0];
        let input = Encoding::DailyReturns.input(&closes);
        assert!((input[0] - 10.0).abs() < 1e-9);
        assert!((input[1] + 10.0).abs() < 1e-9);
        assert!((Encoding::DailyReturns.target(&closes, 108.9) - 0.1).abs() < 1e-9);
    }

    #[test]
    fn historical_pattern_backtest_does_not_read_future_prices() {
        let mut prices: Vec<Price> = (0..80)
            .map(|index| Price {
                date: format!("2025-01-{index:02}"),
                close: 50.0 + (index as f64 * 0.7).sin() * 5.0 + index as f64,
            })
            .collect();
        let before = historical_pattern_at(&prices, 30, 50).unwrap();
        for price in &mut prices[51..] {
            price.close = 10_000.0;
        }
        let after = historical_pattern_at(&prices, 30, 50).unwrap();
        assert_eq!(before, after);
    }

    #[test]
    fn metrics_compare_percentage_changes_from_the_last_window_close() {
        let conn = Connection::open_in_memory().unwrap();
        db::create_schema(&conn).unwrap();
        let series: Vec<(String, Vec<Price>)> = [("LOW", 1.0), ("HIGH", 10.0)]
            .into_iter()
            .map(|(ticker, scale)| {
                let prices: Vec<Price> = (0..WINDOW)
                    .map(|index| 10.0 + 0.5 * index as f64)
                    .chain([25.0; AHEAD])
                    .enumerate()
                    .map(|(index, close)| Price {
                        date: format!("2025-02-{:02}", index + 1),
                        close: scale * close,
                    })
                    .collect();
                (ticker.to_owned(), prices)
            })
            .collect();
        let networks = NETWORKS.map(|(method, encoding)| (method, Network::new(encoding)));
        calculate_metrics(&conn, &series, &networks, "2025-01-31").unwrap();
        let linear = db::metrics(&conn)
            .unwrap()
            .into_iter()
            .find(|metric| metric.method == LINEAR)
            .unwrap();
        // Each stock projects +12.5% from its last window close but rises 25%.
        assert!((linear.mean_abs_error - 12.5).abs() < 1e-9);
        assert!(linear.stddev_abs_error < 1e-9);
        assert_eq!(linear.sample_count, 2);
    }

    #[test]
    fn metrics_report_hit_rate_pick_return_and_no_change_baseline() {
        let conn = Connection::open_in_memory().unwrap();
        db::create_schema(&conn).unwrap();
        let series: Vec<(String, Vec<Price>)> = [
            ("UP", 10.0, 20.0, 25.0),
            ("DOWN", 20.0, 10.0, 11.0),
            ("MISS", 10.0, 20.0, 18.0),
        ]
        .into_iter()
        .map(|(ticker, first, last, target)| {
            let prices: Vec<Price> = (0..WINDOW)
                .map(|index| first + (last - first) * index as f64 / (WINDOW - 1) as f64)
                .chain([target; AHEAD])
                .enumerate()
                .map(|(index, close)| Price {
                    date: format!("2025-02-{:02}", index + 1),
                    close,
                })
                .collect();
            (ticker.to_owned(), prices)
        })
        .collect();
        let networks = NETWORKS.map(|(method, encoding)| (method, Network::new(encoding)));
        calculate_metrics(&conn, &series, &networks, "2025-01-31").unwrap();
        let metrics = db::metrics(&conn).unwrap();
        let linear = metrics
            .iter()
            .find(|metric| metric.method == LINEAR)
            .unwrap();
        let baseline = metrics
            .iter()
            .find(|metric| metric.method == NO_CHANGE)
            .unwrap();

        // Linear projects +12.5%, -25%, +12.5%; actual changes are +25%, +10%, -10%.
        assert!((linear.hit_rate.unwrap() - 100.0 / 3.0).abs() < 1e-9);
        assert!((linear.pick_return.unwrap() - 7.5).abs() < 1e-9);
        assert!((baseline.mean_abs_error - 15.0).abs() < 1e-9);
        assert!(baseline.hit_rate.is_none());
        assert!((baseline.pick_return.unwrap() - 25.0 / 3.0).abs() < 1e-9);
        assert_eq!(baseline.sample_count, 3);
    }

    #[test]
    fn training_stores_both_networks_and_their_forecasts() {
        let mut conn = Connection::open_in_memory().unwrap();
        db::create_schema(&conn).unwrap();
        db::replace_stocks(
            &conn,
            &[db::Stock {
                ticker: "TEST".into(),
                name: "Test".into(),
                sector: String::new(),
            }],
        )
        .unwrap();
        let first_day = NaiveDate::from_ymd_opt(2025, 1, 1).unwrap();
        let prices: Vec<Price> = (0..60)
            .map(|index| Price {
                date: (first_day + chrono::Days::new(index)).to_string(),
                close: 100.0 + (index as f64 * 0.3).sin() * 5.0 + index as f64 * 0.2,
            })
            .collect();
        db::insert_prices(&mut conn, "TEST", &prices).unwrap();

        train_model(&conn).unwrap();
        calculate_and_store(&conn).unwrap();
        assert!(!model_needs_training(&conn).unwrap());
        let forecasts = db::forecasts(&conn).unwrap();
        assert!(forecasts.iter().any(|row| row.method == NEURAL_RETURNS));
        let metrics = db::metrics(&conn).unwrap();
        assert!(metrics.iter().any(|row| row.method == NEURAL_RETURNS));
    }

    #[test]
    fn absolute_error_training_tracks_the_median_not_the_mean() {
        // Five-session moves of 0%, +1%, +1%, +2% and +100%: median +1%, mean about +21%.
        let windows: Vec<Vec<Price>> = [100.0, 101.0, 101.0, 102.0, 200.0]
            .repeat(100)
            .into_iter()
            .map(|future| {
                [100.0; WINDOW]
                    .into_iter()
                    .chain([future; AHEAD])
                    .map(|close| Price {
                        date: String::new(),
                        close,
                    })
                    .collect()
            })
            .collect();
        let windows: Vec<&[Price]> = windows.iter().map(Vec::as_slice).collect();
        let network = train_network(Encoding::DailyReturns, &windows);
        assert!((network.forecast(&[100.0; WINDOW]) - 101.0).abs() < 0.5);
    }

    #[test]
    fn metrics_score_every_non_overlapping_period_after_the_cutoff() {
        let conn = Connection::open_in_memory().unwrap();
        db::create_schema(&conn).unwrap();
        let first_day = NaiveDate::from_ymd_opt(2025, 2, 1).unwrap();
        let prices: Vec<Price> = (0..WINDOW + 3 * AHEAD)
            .map(|index| Price {
                date: (first_day + chrono::Days::new(index as u64)).to_string(),
                close: 100.0 + index as f64,
            })
            .collect();
        let networks = NETWORKS.map(|(method, encoding)| (method, Network::new(encoding)));
        calculate_metrics(&conn, &[("TEST".to_owned(), prices)], &networks, "2025-01-31").unwrap();
        let linear = db::metrics(&conn)
            .unwrap()
            .into_iter()
            .find(|metric| metric.method == LINEAR)
            .unwrap();
        // Windows ending on sessions 21, 26 and 31, each scored on the following five sessions.
        assert_eq!(linear.sample_count, 3);
    }
}
