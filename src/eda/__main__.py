"""python -m src.eda: writes the old vs new style table to data/eda/old_vs_new.csv."""

from .compare import old_vs_new

table = old_vs_new()
table.to_csv("data/eda/old_vs_new.csv")
print(table.to_string())
