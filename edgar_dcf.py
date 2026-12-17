"""
Live SEC EDGAR XBRL Extraction & Unlevered DCF Valuation Engine
Author: Keegan Carey (keegandcarey@outlook.com)

Pulls real-time 10-K GAAP facts from data.sec.gov/api/xbrl/companyfacts/,
computes historical Free Cash Flow, and runs a 5-year DCF & WACC sensitivity grid.
"""

import argparse
from pathlib import Path
import requests
import pandas as pd
import numpy as np

# SEC fair-access policy requires a declared User-Agent with name & email
SEC_HEADERS = {
    "User-Agent": "KeeganCareyPortfolio ValuationEngine/1.0 (keegandcarey@outlook.com)",
    "Accept-Encoding": "gzip, deflate",
}

REVENUE_TAGS = [
    "Revenues",
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "SalesRevenueNet",
]
OCF_TAGS = [
    "NetCashProvidedByUsedInOperatingActivities",
    "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",
]
CAPEX_TAGS = [
    "PaymentsToAcquirePropertyPlantAndEquipment",
    "PaymentsToAcquireProductiveAssets",
]


def fetch_company_facts(cik: str) -> dict:
    cik_padded = str(cik).zfill(10)
    url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik_padded}.json"
    resp = requests.get(url, headers=SEC_HEADERS, timeout=30)
    resp.raise_for_status()
    return resp.json()


def extract_annual_series(us_gaap: dict, candidate_tags: list[str]) -> pd.Series:
    """Extracts full-year (10-K, ~350-380 day duration) USD observations across tag changes."""
    records = []
    for tag in candidate_tags:
        if tag not in us_gaap:
            continue
        units = us_gaap[tag].get("units", {}).get("USD", [])
        for obs in units:
            if obs.get("form") != "10-K" or "start" not in obs or "end" not in obs:
                continue
            days = (pd.to_datetime(obs["end"]) - pd.to_datetime(obs["start"])).days
            if 350 <= days <= 380:
                fy_year = pd.to_datetime(obs["end"]).year
                records.append(
                    {
                        "year": fy_year,
                        "end": obs["end"],
                        "filed": obs.get("filed", ""),
                        "val": float(obs["val"]),
                    }
                )
    if not records:
        return pd.Series(dtype=float)
    df = pd.DataFrame(records).sort_values(["year", "filed"]).drop_duplicates("year", keep="last")
    return df.set_index("year")["val"]


def build_dcf(
    base_fcf: float,
    growth_rate: float = 0.055,
    wacc: float = 0.09,
    terminal_growth: float = 0.025,
    horizon: int = 5,
) -> dict:
    years = np.arange(1, horizon + 1)
    projected_fcf = np.array([base_fcf * ((1 + growth_rate) ** t) for t in years])
    discount_factors = (1 + wacc) ** years
    pv_fcfs = projected_fcf / discount_factors

    terminal_fcf = projected_fcf[-1] * (1 + terminal_growth)
    terminal_value = terminal_fcf / (wacc - terminal_growth)
    pv_terminal = terminal_value / ((1 + wacc) ** horizon)
    enterprise_value = float(pv_fcfs.sum() + pv_terminal)

    return {
        "projected_fcf": projected_fcf,
        "pv_fcfs_sum": float(pv_fcfs.sum()),
        "pv_terminal": float(pv_terminal),
        "enterprise_value": enterprise_value,
    }


def sensitivity_matrix(base_fcf: float, growth_rate: float) -> pd.DataFrame:
    wacc_range = [0.075, 0.0825, 0.090, 0.0975, 0.105]
    tg_range = [0.015, 0.020, 0.025, 0.030]
    grid = {}
    for tg in tg_range:
        col = {}
        for w in wacc_range:
            ev = build_dcf(base_fcf, growth_rate=growth_rate, wacc=w, terminal_growth=tg)["enterprise_value"]
            col[f"WACC_{w:.2%}"] = round(ev / 1e9, 2)  # USD Billions
        grid[f"TGR_{tg:.1%}"] = col
    return pd.DataFrame(grid)


def main():
    parser = argparse.ArgumentParser(description="Run SEC EDGAR XBRL DCF Valuation")
    parser.add_argument("--cik", default="0000076334", help="SEC CIK (default: 0000076334 Parker-Hannifin)")
    parser.add_argument("--wacc", type=float, default=0.09, help="Base WACC assumption (default: 0.09)")
    parser.add_argument("--tgr", type=float, default=0.025, help="Terminal growth rate (default: 0.025)")
    args = parser.parse_args()

    out_dir = Path("output")
    out_dir.mkdir(exist_ok=True)

    facts = fetch_company_facts(args.cik)
    entity_name = facts.get("entityName", f"CIK {args.cik}")
    us_gaap = facts["facts"]["us-gaap"]

    rev = extract_annual_series(us_gaap, REVENUE_TAGS)
    ocf = extract_annual_series(us_gaap, OCF_TAGS)
    capex = extract_annual_series(us_gaap, CAPEX_TAGS)

    hist = pd.DataFrame({"Revenue_USD": rev, "OperatingCashFlow_USD": ocf, "CapEx_USD": capex}).dropna()
    hist["FreeCashFlow_USD"] = hist["OperatingCashFlow_USD"] - hist["CapEx_USD"]
    hist["FCF_Margin"] = hist["FreeCashFlow_USD"] / hist["Revenue_USD"]
    hist_recent = hist.tail(5).copy()
    hist_recent.to_csv(out_dir / "historical_10k_financials.csv")

    # Derive conservative 5-yr revenue/FCF growth capped between 3% and 8% for mid/large-cap industrials
    rev_cagr = (hist_recent["Revenue_USD"].iloc[-1] / hist_recent["Revenue_USD"].iloc[0]) ** (
        1 / max(len(hist_recent) - 1, 1)
    ) - 1
    modeled_growth = float(np.clip(rev_cagr, 0.03, 0.08))
    base_fcf = float(hist_recent["FreeCashFlow_USD"].iloc[-1])

    dcf = build_dcf(base_fcf, growth_rate=modeled_growth, wacc=args.wacc, terminal_growth=args.tgr)
    sens = sensitivity_matrix(base_fcf, growth_rate=modeled_growth)
    sens.to_csv(out_dir / "ev_sensitivity_billions_usd.csv")

    print(f"=== {entity_name} (CIK: {args.cik}) — SEC EDGAR 10-K DCF Summary ===")
    print(hist_recent[["Revenue_USD", "OperatingCashFlow_USD", "CapEx_USD", "FreeCashFlow_USD"]])
    print(f"\nLatest 10-K FCF: ${base_fcf / 1e9:.2f}B | Modeled 5-Yr FCF Growth: {modeled_growth:.2%}")
    print(f"Implied Enterprise Value (@ {args.wacc:.2%} WACC, {args.tgr:.1%} TGR): ${dcf['enterprise_value'] / 1e9:.2f}B")
    print("\nEnterprise Value Sensitivity ($ Billions):")
    print(sens)


if __name__ == "__main__":
    main()
