import os
import csv
import json
import random
import hashlib
from datetime import datetime, timedelta
from faker import Faker

fake = Faker(locale="en_IN")

BANKS = ["HDFC", "SBI", "ICICI"]
TXNS_PER_BANK = 5000

DATA_DIR = os.path.dirname(os.path.abspath(__file__))

# -----------------------------
# Helper functions
# -----------------------------
def sha12(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def generate_accounts(bank):
    return [f"{bank}-ACC-{i:04d}" for i in range(1, 201)]


def random_timestamp():
    now = datetime.now()
    past = now - timedelta(days=30)
    return fake.date_time_between(start_date=past, end_date=now).isoformat()


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["txn_id", "bank", "sender", "receiver", "amount", "timestamp", "is_fraud"]
        )
        writer.writerows(rows)


# -----------------------------
# Graph containers
# -----------------------------
graph_nodes = {}
graph_edges = []


def add_node(account, bank):
    h = sha12(account)
    if h not in graph_nodes:
        graph_nodes[h] = {"id": h, "bank": bank, "risk": 0.0}
    return h


def add_edge(sender, receiver, amount, bank):
    s = add_node(sender, bank)
    r = add_node(receiver, bank)

    graph_edges.append(
        {
            "source": s,
            "target": r,
            "amount": amount,
            "bank": bank,
        }
    )


# -----------------------------
# Fraud patterns
# -----------------------------
def inject_structuring(bank, rows, accounts, start_txn):
    txn_id = start_txn
    fraud_accounts = accounts[:5]

    for _ in range(150):
        sender = random.choice(fraud_accounts)
        receiver = random.choice(accounts[10:150])
        amount = random.randint(9000, 9999)

        rows.append(
            [
                txn_id,
                bank,
                sender,
                receiver,
                amount,
                random_timestamp(),
                1,
            ]
        )

        add_edge(sender, receiver, amount, bank)
        txn_id += 1

    return txn_id


def inject_cycle(bank, rows, accounts, start_txn):
    txn_id = start_txn
    cycle_accounts = accounts[9:15]  # 0010-0015

    for _ in range(80):
        for i in range(len(cycle_accounts)):
            sender = cycle_accounts[i]
            receiver = cycle_accounts[(i + 1) % len(cycle_accounts)]
            amount = random.randint(48000, 52000)

            rows.append(
                [
                    txn_id,
                    bank,
                    sender,
                    receiver,
                    amount,
                    random_timestamp(),
                    1,
                ]
            )

            add_edge(sender, receiver, amount, bank)
            txn_id += 1

    return txn_id


def inject_cross_bank(bank, rows, accounts, start_txn):
    txn_id = start_txn

    mule = f"{bank}-ACC-0020"
    mule_out = f"{bank}-ACC-0021"

    senders = accounts[30:120]

    for _ in range(60):
        sender = random.choice(senders)
        amount = random.randint(15000, 70000)

        rows.append(
            [
                txn_id,
                bank,
                sender,
                mule,
                amount,
                random_timestamp(),
                1,
            ]
        )
        add_edge(sender, mule, amount, bank)
        txn_id += 1

        forwarded = int(amount * 0.95)

        rows.append(
            [
                txn_id,
                bank,
                mule,
                mule_out,
                forwarded,
                random_timestamp(),
                1,
            ]
        )
        add_edge(mule, mule_out, forwarded, bank)
        txn_id += 1

    return txn_id


# -----------------------------
# Normal transactions
# -----------------------------
def generate_normal(bank, rows, accounts, start_txn, target_total):
    txn_id = start_txn

    while len(rows) < target_total:
        sender = random.choice(accounts)
        receiver = random.choice(accounts)

        if sender == receiver:
            continue

        amount = random.randint(100, 200000)

        fraud = 1 if random.random() < 0.05 else 0

        rows.append(
            [
                txn_id,
                bank,
                sender,
                receiver,
                amount,
                random_timestamp(),
                fraud,
            ]
        )

        add_edge(sender, receiver, amount, bank)

        txn_id += 1

    return txn_id


# -----------------------------
# Main generation
# -----------------------------
bank_samples = {}

for bank in BANKS:
    accounts = generate_accounts(bank)
    rows = []
    txn_id = 1

    txn_id = inject_structuring(bank, rows, accounts, txn_id)
    txn_id = inject_cycle(bank, rows, accounts, txn_id)
    txn_id = inject_cross_bank(bank, rows, accounts, txn_id)

    txn_id = generate_normal(bank, rows, accounts, txn_id, TXNS_PER_BANK)

    csv_path = os.path.join(DATA_DIR, f"{bank}_transactions.csv")
    write_csv(csv_path, rows)

    bank_samples[bank] = rows[0]


# -----------------------------
# Write combined graph
# -----------------------------
graph = {
    "nodes": list(graph_nodes.values()),
    "edges": graph_edges,
}

with open(os.path.join(DATA_DIR, "combined_graph.json"), "w", encoding="utf-8") as f:
    json.dump(graph, f, indent=2)


# -----------------------------
# Summary
# -----------------------------
total_txns = 0
fraud_count = 0

for bank in BANKS:
    path = os.path.join(DATA_DIR, f"{bank}_transactions.csv")
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    total_txns += len(rows)
    fraud_count += sum(int(r["is_fraud"]) for r in rows)

fraud_pct = (fraud_count / total_txns) * 100

print("\nDATA GENERATION SUMMARY")
print("-----------------------")
print(f"Total Transactions: {total_txns}")
print(f"Fraud Transactions: {fraud_count}")
print(f"Fraud Percentage : {fraud_pct:.2f}%")

print("\nSample Rows:")
for bank, row in bank_samples.items():
    print(bank, row)

print("\nFiles created:")
print(" - data/HDFC_transactions.csv")
print(" - data/SBI_transactions.csv")
print(" - data/ICICI_transactions.csv")
print(" - data/combined_graph.json")
