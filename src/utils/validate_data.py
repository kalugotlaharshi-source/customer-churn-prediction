import pandas as pd
import great_expectations as ge
from typing import Tuple, List


def validate_telco_data(df) -> Tuple[bool, List[str]]:
    """
    Comprehensive data validation for Telco Customer Churn dataset using Great Expectations.

    This function implements critical data quality checks that must pass before model training.
    It validates data integrity, business logic constraints, and statistical properties
    that the ML model expects.
    """

    print("🔍 Starting data validation with Great Expectations...")

    # =====================================================
    # FIX: Convert TotalCharges to numeric
    # =====================================================
    df = df.copy()

    # Convert strings/blanks to numeric
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    # Remove rows where TotalCharges couldn't be converted
    df = df.dropna(subset=["TotalCharges"])

    # Convert numeric columns just to be safe
    df["tenure"] = pd.to_numeric(df["tenure"], errors="coerce")
    df["MonthlyCharges"] = pd.to_numeric(df["MonthlyCharges"], errors="coerce")

    # Create Great Expectations dataset
    ge_df = ge.dataset.PandasDataset(df)

    # === SCHEMA VALIDATION ===
    print("   📋 Validating schema and required columns...")

    ge_df.expect_column_to_exist("customerID")
    ge_df.expect_column_values_to_not_be_null("customerID")

    ge_df.expect_column_to_exist("gender")
    ge_df.expect_column_to_exist("Partner")
    ge_df.expect_column_to_exist("Dependents")

    ge_df.expect_column_to_exist("PhoneService")
    ge_df.expect_column_to_exist("InternetService")
    ge_df.expect_column_to_exist("Contract")

    ge_df.expect_column_to_exist("tenure")
    ge_df.expect_column_to_exist("MonthlyCharges")
    ge_df.expect_column_to_exist("TotalCharges")

    # === BUSINESS LOGIC ===
    print("   💼 Validating business logic constraints...")

    ge_df.expect_column_values_to_be_in_set("gender", ["Male", "Female"])

    ge_df.expect_column_values_to_be_in_set("Partner", ["Yes", "No"])
    ge_df.expect_column_values_to_be_in_set("Dependents", ["Yes", "No"])
    ge_df.expect_column_values_to_be_in_set("PhoneService", ["Yes", "No"])

    ge_df.expect_column_values_to_be_in_set(
        "Contract",
        ["Month-to-month", "One year", "Two year"]
    )

    ge_df.expect_column_values_to_be_in_set(
        "InternetService",
        ["DSL", "Fiber optic", "No"]
    )

    # === NUMERIC VALIDATION ===
    print("   📊 Validating numeric ranges and business constraints...")

    ge_df.expect_column_values_to_be_between(
        "tenure",
        min_value=0
    )

    ge_df.expect_column_values_to_be_between(
        "MonthlyCharges",
        min_value=0
    )

    ge_df.expect_column_values_to_be_between(
        "TotalCharges",
        min_value=0
    )

    # === STATISTICAL VALIDATION ===
    print("   📈 Validating statistical properties...")

    ge_df.expect_column_values_to_be_between(
        "tenure",
        min_value=0,
        max_value=120
    )

    ge_df.expect_column_values_to_be_between(
        "MonthlyCharges",
        min_value=0,
        max_value=200
    )

    ge_df.expect_column_values_to_not_be_null("tenure")
    ge_df.expect_column_values_to_not_be_null("MonthlyCharges")
    ge_df.expect_column_values_to_not_be_null("TotalCharges")

    # === DATA CONSISTENCY ===
    print("   🔗 Validating data consistency...")

    ge_df.expect_column_pair_values_A_to_be_greater_than_B(
        column_A="TotalCharges",
        column_B="MonthlyCharges",
        or_equal=True,
        mostly=0.95
    )

    # === RUN VALIDATION ===
    print("   ⚙️ Running complete validation suite...")

    results = ge_df.validate()

    failed_expectations = []

    for r in results["results"]:
        if not r["success"]:
            failed_expectations.append(
                r["expectation_config"]["expectation_type"]
            )

    total_checks = len(results["results"])
    passed_checks = sum(r["success"] for r in results["results"])
    failed_checks = total_checks - passed_checks

    if results["success"]:
        print(
            f"✅ Data validation PASSED: {passed_checks}/{total_checks} checks successful"
        )
    else:
        print(
            f"❌ Data validation FAILED: {failed_checks}/{total_checks} checks failed"
        )
        print(f"Failed expectations: {failed_expectations}")

    return results["success"], failed_expectations