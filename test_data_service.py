from backend.services.data_service import (
    load_dataset,
    get_dataset_overview,
    get_summary_statistics,
    get_correlations,
    get_target_analysis
)

df = load_dataset("data/Iris.csv")

print("\nDATASET OVERVIEW")
print(get_dataset_overview(df))

print("\nSUMMARY STATISTICS")
print(get_summary_statistics(df))

print("\nCORRELATIONS")
print(get_correlations(df))

print("\nTARGET ANALYSIS")
print(get_target_analysis(df, "Species"))