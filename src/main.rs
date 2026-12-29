mod db;
mod forecast;
mod provider;
mod site;

use anyhow::{Context, Result};
use clap::Parser;
use directories::ProjectDirs;
use std::path::PathBuf;

#[derive(Debug, Parser)]
#[command(version, about)]
struct Args {
    /// Initialize the database and download constituents and price history.
    #[arg(long, conflicts_with_all = ["update", "train", "build_site"])]
    init: bool,
    /// Fetch prices not yet present in the database, then refresh forecasts and site.
    #[arg(long)]
    update: bool,
    /// Train (or retrain) the neural networks from stored historical windows.
    #[arg(long, conflicts_with = "build_site")]
    train: bool,
    /// Rebuild the static dashboard using the latest stored forecasts.
    #[arg(long, conflicts_with = "update")]
    build_site: bool,
    /// Override the platform data directory (useful for deployments and tests).
    #[arg(long, value_name = "PATH")]
    data_dir: Option<PathBuf>,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let data_dir = args.data_dir.unwrap_or_else(default_data_dir);
    std::fs::create_dir_all(&data_dir)
        .with_context(|| format!("creating data directory {}", data_dir.display()))?;
    let db_path = data_dir.join("pimp-my-stock.sqlite3");
    let mut conn = db::open(&db_path)?;

    if args.init {
        initialize(&mut conn)?;
        let split_detected = provider::update_prices(&mut conn)?;
        forecast::refresh_patterns(&conn)?;
        if split_detected || forecast::model_needs_training(&conn)? {
            forecast::train_model(&conn)?;
        }
        forecast::calculate_and_store(&conn)?;
        site::build(&conn, &data_dir.join("site"))?;
        return Ok(());
    }

    if args.build_site {
        site::build(&conn, &data_dir.join("site"))?;
        println!("Dashboard written to {}", data_dir.join("site").display());
        return Ok(());
    }

    let mut split_detected = false;
    if args.update || args.train || no_action_requested() {
        initialize_if_needed(&mut conn)?;
        split_detected = provider::update_prices(&mut conn)?;
        forecast::refresh_patterns(&conn)?;
    }

    if args.train || split_detected || forecast::model_needs_training(&conn)? {
        forecast::train_model(&conn)?;
    }

    if args.update || no_action_requested() {
        forecast::calculate_and_store(&conn)?;
        site::build(&conn, &data_dir.join("site"))?;
        println!("Dashboard written to {}", data_dir.join("site").display());
    }
    Ok(())
}

fn no_action_requested() -> bool {
    !std::env::args().any(|arg| {
        matches!(
            arg.as_str(),
            "--init" | "--update" | "--train" | "--build-site"
        )
    })
}

fn default_data_dir() -> PathBuf {
    ProjectDirs::from("com", "PimpMyStock", "PimpMyStock")
        .map(|dirs| dirs.data_dir().to_path_buf())
        .unwrap_or_else(|| PathBuf::from("data"))
}

fn initialize_if_needed(conn: &mut rusqlite::Connection) -> Result<()> {
    if db::stock_count(conn)? == 0 {
        initialize(conn)?;
    }
    Ok(())
}

fn initialize(conn: &mut rusqlite::Connection) -> Result<()> {
    db::create_schema(conn)?;
    if db::stock_count(conn)? == 0 {
        let stocks = provider::fetch_constituents()?;
        db::replace_stocks(conn, &stocks)?;
    }
    Ok(())
}
