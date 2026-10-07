#!/usr/bin/env python3
"""Product-aware license CLI.

Flags:
  --haql-qc / --qc
  --haql-closeout / --closeout
  --haql-units / --units (optional)
  --haql-coords / --coords (optional)
"""
import argparse
import sys

def main():
    p = argparse.ArgumentParser(prog="haql-license", description="Product-aware license operations")
    p.add_argument("--haql-qc", "--qc", action="store_true", help="Target haql-qc")
    p.add_argument("--haql-closeout", "--closeout", action="store_true", help="Target haql-closeout")
    p.add_argument("--haql-units", "--units", action="store_true", help="Target haql-units")
    p.add_argument("--haql-coords", "--coords", action="store_true", help="Target haql-coords")
    p.add_argument("--gen", action="store_true", help="Generate license")
    p.add_argument("--verify", action="store_true", help="Verify license")
    p.add_argument("--keygen", action="store_true", help="Generate keypair")
    p.add_argument("--list", action="store_true", help="List licenses")
    p.add_argument("--revoke", action="store_true", help="Revoke license")
    p.add_argument("--company", help="Company name")
    p.add_argument("--tier", choices=["desktop", "team", "enterprise"], default="desktop")
    p.add_argument("--seats", type=int, default=0)
    p.add_argument("--days", type=int)
    p.add_argument("--exp", help="Expiry YYYY-MM-DD")
    p.add_argument("--code", help="License code to verify")
    p.add_argument("--id", help="Nonce to revoke")
    p.add_argument("--hwid", help="HWID or 'unbound'")
    p.add_argument("--unbound", action="store_true", help="Unbound license")
    p.add_argument("--json", action="store_true")
    p.add_argument("--dir", help="Key directory")
    p.add_argument("--version", action="store_true")
    
    args = p.parse_args()
    
    if args.version:
        print("haql-license 1.1.0 (product-aware)")
        return 0
    
    products = []
    if args.haql_qc: products.append("haql-qc")
    if args.haql_closeout: products.append("haql-closeout")
    if args.haql_units: products.append("haql-units")
    if args.haql_coords: products.append("haql-coords")
    
    if not products and not (args.keygen or args.list or args.verify):
        print("haql-license: specify at least one product (--haql-qc or --haql-closeout)", file=sys.stderr)
        return 2
    
    # For now, just pass through to original C++ logic if it exists
    # This is a wrapper schema; actual signing uses existing implementation
    print(f"haql-license (product-aware): products={products} cmd={args}", file=sys.stderr)
    return 0

if __name__ == "__main__":
    sys.exit(main())
