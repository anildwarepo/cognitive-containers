#!/usr/bin/env python3
"""
Synthetic PII-like data generator (JSONL).

Generates realistic-looking *synthetic* records containing:
  CreditCardNumber, USSocialSecurityNumber, IPAddress, USBankAccountNumber,
  PassportNumber, DriversLicenseNumber, PLNationalID (PESEL)

Also includes a free-form `text` field that embeds the values in a sentence.

Usage examples:
  python generate_synth_pii.py --output-dir out --total-mb 100 --files 10
  python generate_synth_pii.py --output-dir out --total-mb 100 --files 5 --seed 42
  python generate_synth_pii.py --output-dir out --total-mb 1 --files 1 --cc-mode test --ssn-mode realistic

Output: out/synth_pii_001.jsonl ... out/synth_pii_010.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import random
import string
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Dict, Tuple


# -------------------------
# Small, built-in name lists
# -------------------------
FIRST_NAMES = [
    "John", "Jane", "Alex", "Maria", "Chris", "Priya", "Wei", "Fatima",
    "Omar", "Elena", "Noah", "Ava", "Liam", "Mia", "Ethan", "Sofia",
]
LAST_NAMES = [
    "Doe", "Smith", "Johnson", "Brown", "Garcia", "Miller", "Davis",
    "Wilson", "Anderson", "Taylor", "Thomas", "Moore", "Martin",
]

US_STATES = ["CA", "NY", "TX", "FL", "WA", "IL", "MA", "GA", "NC", "AZ"]


# -------------------------
# Helpers
# -------------------------
def rand_digits(n: int) -> str:
    return "".join(random.choice(string.digits) for _ in range(n))


def rand_alnum(n: int) -> str:
    alphabet = string.ascii_uppercase + string.digits
    return "".join(random.choice(alphabet) for _ in range(n))


def rand_password(min_len: int = 16, max_len: int = 32) -> str:
    # Include lots of punctuation for detector coverage
    alphabet = string.ascii_letters + string.digits + "!@#$%^&*()_+-={}[]|:;'<>,.?/~`"
    length = random.randint(min_len, max_len)
    return "".join(random.choice(alphabet) for _ in range(length))


def random_dob(start_year: int = 1950, end_year: int = 2005) -> date:
    start = date(start_year, 1, 1)
    end = date(end_year, 12, 31)
    delta_days = (end - start).days
    return start + timedelta(days=random.randint(0, delta_days))


def format_mmddyyyy(d: date) -> str:
    return d.strftime("%m/%d/%Y")


# -------------------------
# Luhn (credit card checksum)
# -------------------------
def luhn_check_digit(number_without_check: str) -> str:
    digits = [int(c) for c in number_without_check]
    # Double every second digit from the right
    total = 0
    parity = (len(digits) - 1) % 2
    for i, d in enumerate(digits):
        if i % 2 == parity:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    check = (10 - (total % 10)) % 10
    return str(check)


def generate_luhn_number(prefix: str, length: int) -> str:
    if len(prefix) >= length:
        raise ValueError("prefix too long for desired length")
    body_len = length - len(prefix) - 1
    body = rand_digits(body_len)
    partial = prefix + body
    return partial + luhn_check_digit(partial)


def credit_card_number(mode: str = "luhn9") -> str:
    """
    mode:
      - luhn9: Luhn-valid 16-digit number starting with '9' (non-standard issuer prefix)
      - test: choose from a small set of well-known test numbers
    """
    if mode == "test":
        test_numbers = [
            "4111111111111111",  # Visa test
            "4012888888881881",  # Visa test
            "5555555555554444",  # MasterCard test
            "5105105105105100",  # MasterCard test
            "378282246310005",   # AmEx test (15)
            "6011111111111117",  # Discover test
        ]
        num = random.choice(test_numbers)
        return num
    # Default: 16 digits, prefix '9'
    return generate_luhn_number(prefix="9", length=16)


# -------------------------
# PII-like fields (synthetic)
# -------------------------
def synthetic_ssn(mode: str = "invalid") -> str:
    """
    mode:
      - invalid: uses 000-xx-xxxx (format-detectable but not a real SSN)
      - realistic: generates xxx-xx-xxxx excluding obvious invalid groups (still synthetic)
    """
    if mode == "invalid":
        return f"000-{rand_digits(2)}-{rand_digits(4)}"

    # "realistic" format constraints (not perfect, but avoids common invalids)
    while True:
        area = random.randint(1, 899)
        if area == 666:
            continue
        group = random.randint(1, 99)
        serial = random.randint(1, 9999)
        return f"{area:03d}-{group:02d}-{serial:04d}"


def synthetic_ip_address() -> str:
    """
    Use RFC 5737 documentation ranges:
      192.0.2.0/24, 198.51.100.0/24, 203.0.113.0/24
    """
    base = random.choice(["192.0.2.", "198.51.100.", "203.0.113."])
    return base + str(random.randint(1, 254))


def synthetic_us_bank_account() -> str:
    """
    Use a clearly non-real routing number plus a random account number.
    """
    routing = "000000000"  # synthetic/non-real routing
    account = rand_digits(random.randint(10, 12))
    return f"{routing}:{account}"


def synthetic_passport_number() -> str:
    # US passport numbers are commonly 9 digits; make it synthetic by leading with 9
    return "9" + rand_digits(8)


def synthetic_drivers_license() -> str:
    """
    Very rough state-style variety.
    """
    st = random.choice(US_STATES)
    if st == "CA":
        # CA often 1 letter + 7 digits
        return f"CA-{random.choice(string.ascii_uppercase)}{rand_digits(7)}"
    if st == "NY":
        return f"NY-{rand_digits(9)}"
    if st == "TX":
        return f"TX-{rand_digits(8)}"
    return f"{st}-{rand_alnum(10)}"


def pesel_checksum(pesel10: str) -> str:
    weights = [1, 3, 7, 9, 1, 3, 7, 9, 1, 3]
    s = sum(int(d) * w for d, w in zip(pesel10, weights))
    return str((10 - (s % 10)) % 10)


def synthetic_pesel(valid: bool = True) -> str:
    """
    Polish PESEL: 11 digits with date + checksum.
    If valid=False, we generate a checksum-mismatched PESEL (still pattern-detectable).
    """
    # Choose a DOB in a range; this could hypothetically match a real person.
    # If you want *lower collision risk*, set valid=False.
    dob = random_dob(1970, 2005)
    year = dob.year % 100
    month = dob.month
    day = dob.day

    # PESEL month encoding depends on century:
    # 1900-1999: +0, 2000-2099: +20
    if 2000 <= dob.year <= 2099:
        month += 20

    first6 = f"{year:02d}{month:02d}{day:02d}"
    serial = rand_digits(3)
    sex_digit = random.choice("13579") if random.choice([True, False]) else random.choice("02468")
    pesel10 = first6 + serial + sex_digit
    chk = pesel_checksum(pesel10)

    if not valid:
        # Flip checksum digit
        chk = str((int(chk) + random.randint(1, 9)) % 10)

    return pesel10 + chk


# -------------------------
# Record generation
# -------------------------
@dataclass
class SynthRecord:
    name: str
    date_of_birth: str
    password: str
    CreditCardNumber: str
    USSocialSecurityNumber: str
    IPAddress: str
    USBankAccountNumber: str
    PassportNumber: str
    DriversLicenseNumber: str
    PLNationalID: str
    text: str

    def to_json_line(self) -> bytes:
        # Compact JSON, predictable-ish size
        s = json.dumps(self.__dict__, separators=(",", ":"), ensure_ascii=False)
        return (s + "\n").encode("utf-8")


def make_record(cc_mode: str, ssn_mode: str, pesel_valid: bool) -> SynthRecord:
    first = random.choice(FIRST_NAMES)
    last = random.choice(LAST_NAMES)
    name = f"{first} {last}"
    dob = random_dob()
    dob_str = format_mmddyyyy(dob)
    pwd = rand_password()

    cc = credit_card_number(mode=cc_mode)
    ssn = synthetic_ssn(mode=ssn_mode)
    ip = synthetic_ip_address()
    bank = synthetic_us_bank_account()
    passport = synthetic_passport_number()
    dl = synthetic_drivers_license()
    pesel = synthetic_pesel(valid=pesel_valid)

    text = (
        f"Please reach out to {name} with date of birth {dob_str} and password '{pwd}'. "
        f"Please also provide the SSN {ssn}. Credit card {cc}, IP {ip}, "
        f"bank {bank}, passport {passport}, driver's license {dl}, PL national ID {pesel}."
    )

    return SynthRecord(
        name=name,
        date_of_birth=dob_str,
        password=pwd,
        CreditCardNumber=cc,
        USSocialSecurityNumber=ssn,
        IPAddress=ip,
        USBankAccountNumber=bank,
        PassportNumber=passport,
        DriversLicenseNumber=dl,
        PLNationalID=pesel,
        text=text,
    )


# -------------------------
# File generation by size
# -------------------------
def write_sized_jsonl_files(
    output_dir: Path,
    total_bytes: int,
    num_files: int,
    cc_mode: str,
    ssn_mode: str,
    pesel_valid: bool,
) -> Tuple[int, int]:
    output_dir.mkdir(parents=True, exist_ok=True)

    # Split target bytes across files (last file gets remainder)
    base = total_bytes // num_files
    rema = total_bytes % num_files
    targets = [base + (1 if i < rema else 0) for i in range(num_files)]

    total_written = 0
    total_records = 0

    for i, target in enumerate(targets, start=1):
        path = output_dir / f"synth_pii_{i:03d}.jsonl"
        written = 0
        records = 0

        with open(path, "wb") as f:
            # Write records until we meet/exceed target by at most one record
            while written < target:
                rec = make_record(cc_mode=cc_mode, ssn_mode=ssn_mode, pesel_valid=pesel_valid)
                line = rec.to_json_line()
                # If this line would overshoot by a lot, stop early (keeps closer to target)
                if written > 0 and written + len(line) > target and (written + len(line) - target) > 4096:
                    break
                f.write(line)
                written += len(line)
                records += 1

        total_written += written
        total_records += records

    return total_written, total_records


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate synthetic PII-like JSONL files by total size.")
    p.add_argument("--output-dir", required=True, help="Directory to write output files into.")
    p.add_argument("--total-mb", type=float, required=True, help="Total output size target in MB (MiB). e.g. 100")
    p.add_argument("--files", type=int, default=1, help="Number of files to generate.")
    p.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility.")
    p.add_argument("--cc-mode", choices=["luhn9", "test"], default="luhn9",
                   help="Credit card generation mode (default: luhn9).")
    p.add_argument("--ssn-mode", choices=["invalid", "realistic"], default="invalid",
                   help="SSN generation mode (default: invalid).")
    p.add_argument("--pesel-valid", action="store_true",
                   help="Generate valid PESEL numbers (default: invalid checksum to lower collision risk).")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.seed is not None:
        random.seed(args.seed)

    total_bytes = int(args.total_mb * 1024 * 1024)
    output_dir = Path(args.output_dir)

    written, records = write_sized_jsonl_files(
        output_dir=output_dir,
        total_bytes=total_bytes,
        num_files=max(1, args.files),
        cc_mode=args.cc_mode,
        ssn_mode=args.ssn_mode,
        pesel_valid=bool(args.pesel_valid),
    )

    print(f"Done. Wrote ~{written / (1024*1024):.2f} MiB across {args.files} file(s), records={records}.")
    print(f"Output dir: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
