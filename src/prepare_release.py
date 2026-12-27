"""Prepare the M5 or Electricity data used by the release experiments."""
import argparse

from .data import electricity, m5_daily_price_tier


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="dataset", required=True)
    m5 = sub.add_parser("m5")
    m5.add_argument("--raw", required=True, help="Directory with the three M5 CSV files")
    m5.add_argument("--output", default="datasets/m5/processed-price-tier-daily")
    m5.add_argument("--seed", type=int, default=20261112)
    elec = sub.add_parser("electricity")
    elec.add_argument("--raw", help="UCI electricity text file")
    elec.add_argument("--download", action="store_true", help="Download from UCI")
    elec.add_argument("--output", default="datasets/electricity/processed")
    elec.add_argument("--limit-series", type=int, default=None,
                      help="Only for small checks, not the paper experiment")
    synthetic = sub.add_parser("synthetic-electricity")
    synthetic.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.dataset == "m5":
        print(m5_daily_price_tier.prepare(args.raw, args.output, args.seed))
    elif args.dataset == "synthetic-electricity":
        electricity.synthetic(args.output)
        print(args.output)
    else:
        if args.raw and args.download:
            parser.error("Choose either --raw or --download")
        if not args.raw and not args.download:
            parser.error("Specify --raw or explicitly choose --download")
        raw = args.raw or electricity.download("datasets/electricity/raw")
        print(electricity.prepare(raw, args.output, args.limit_series))


if __name__ == "__main__":
    main()
