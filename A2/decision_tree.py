# Usage: python3 decision_tree.py GermanCredit_Dataset_modified.xlsx

import sys
import numpy as np
import pandas as pd

FEATURES = ["purpose", "employment", "housing", "job", "foreign_worker"]
TARGET = "Credit_Risk"

# Cost matrix: COST[actual][predicted]
COST = {"good": {"good": 0, "bad": 1},
        "bad":  {"good": 5, "bad": 0}}


def load(path, sheet):
    df = pd.read_excel(path, sheet_name=sheet, header=1, index_col=0)
    df.index = df.index.astype(int).rename("id")
    return df.apply(lambda col: col.str.strip("'"))   # removes the '' 


def entropy(y):
    p = y.value_counts(normalize=True)
    return -(p * np.log2(p)).sum()


def info_gain(df, feature):
    rem = sum(len(part) / len(df) * entropy(part[TARGET])
              for _, part in df.groupby(feature))
    return entropy(df[TARGET]) - rem


def majority(df):
    good = (df[TARGET] == "good").sum()
    bad = (df[TARGET] == "bad").sum()
    return "good" if good > bad else "bad"    # includess tie -> bad 


def id3(df, features):
    node = {"good": (df[TARGET] == "good").sum(),
            "bad": (df[TARGET] == "bad").sum(),
            "label": majority(df)}

    if df[TARGET].nunique() == 1:
        node["why"] = "pure"
        return node
    if not features:
        node["why"] = "A"
        return node
    if (df[features].nunique() == 1).all():
        node["why"] = "I"
        return node


    best = max(features, key=lambda f: info_gain(df, f))
    rest = [f for f in features if f != best]
    node["feature"] = best
    node["children"] = {value: id3(part, rest) for value, part in df.groupby(best)}
    return node


def print_tree(node, prefix="", count=[0]):
    items = list(node["children"].items())
    for i, (value, child) in enumerate(items):
        last = i == len(items) - 1
        line = prefix + ("└── " if last else "├── ") + f"{node['feature']} = {value}"
        counts = f"good={child['good']}, bad={child['bad']}"
        if "feature" in child:
            print(f"{line}  (n={child['good'] + child['bad']}, {counts})  split on '{child['feature']}'")
            print_tree(child, prefix + ("    " if last else "│   "))
        else:
            count[0] += 1
            child["id"] = f"L{count[0]}"
            if child["why"] == "pure":
                why = "pure"
            else:
                rule = "tie -> BAD" if child["good"] == child["bad"] else "majority"
                why = f"{rule} ({child['why']})"
            print(f"{line}  ->  LEAF {child['id']}: {child['label'].upper()}  [{counts}] {why}")


def predict(node, row):
    while "feature" in node:
        value = row[node["feature"]]
        if value not in node["children"]:          # no training data for this value:
            return node["label"], "parent maj."    # use the parent node's majoriity
        node = node["children"][value]
    return node["label"], node["id"]


path = sys.argv[1] if len(sys.argv) > 1 else "GermanCredit_Dataset_modified.xlsx"
train = load(path, "Training Dataset")
test = load(path, "Testing Dataset")

print(" 1. Data exploration ")
for name, df in [("Training", train), ("Testing", test)]:
    print(f"\n{name}: {len(df)} records, {df.isna().sum().sum()} missing values")
    for col in df.columns:
        print(f"  {col}: {df[col].value_counts().to_dict()}")

print("\n 2. Root node: information gain on the training set ")
print(f"H(Credit_Risk) = {entropy(train[TARGET]):.4f}")
for f in sorted(FEATURES, key=lambda f: -info_gain(train, f)):
    print(f"  IG({f}) = {info_gain(train, f):.4f}")

print("\n 3. Decision tree ")
print("(A) = all attributes used, (I) = remaining records identical")
tree = id3(train, FEATURES)
print(f"[ROOT] split on '{tree['feature']}'  (n={len(train)}, good={tree['good']}, bad={tree['bad']})")
print_tree(tree)

print("\n 4. Predictions on the testing set ")
test[["predicted", "leaf"]] = test.apply(lambda row: pd.Series(predict(tree, row)), axis=1)
test.to_csv("test_predictions.csv")
print("Saved to test_predictions.csv")

print("\n 5. Confusion matrix and cost ")
matrix = pd.crosstab(test[TARGET], test["predicted"], rownames=["actual"], colnames=["predicted"])
print(matrix.loc[["good", "bad"], ["good", "bad"]])
cost = sum(COST[a][p] for a, p in zip(test[TARGET], test["predicted"]))
accuracy = (test[TARGET] == test["predicted"]).mean()
print(f"\nAccuracy = {accuracy:.3f}")
print(f"Cost score = {cost}")
