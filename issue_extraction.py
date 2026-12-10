
import pandas as pd

# Load dataset
df = pd.read_csv(
    "data/metainfo.csv",
    sep=";",
    encoding="utf-8-sig",
    engine="python"
)

def extract_issue(summary):
    text = str(summary).lower()

    # Product repair
    if any(word in text for word in [
        "repair", "broken", "damaged",
        "not working", "faulty", "fix"
    ]):
        return "Product Repair"

    # Warranty claim
    elif any(word in text for word in [
        "warranty", "guarantee", "covered"
    ]):
        return "Warranty Claim"

    # Refund / Return
    elif any(word in text for word in [
        "refund", "return", "money back",
        "replacement", "exchange"
    ]):
        return "Refund / Return"

    # Subscription
    elif any(word in text for word in [
        "subscription", "cancel", "membership"
    ]):
        return "Subscription Cancellation"

    # Delivery / Order
    elif any(word in text for word in [
        "delivery", "missing order", "wrong item",
        "late order", "shipment", "shipper"
    ]):
        return "Delivery / Order Issue"

    # Payment
    elif any(word in text for word in [
        "payment", "billing", "charged",
        "transaction", "money"
    ]):
        return "Payment / Billing Issue"

    # Gift card
    elif "gift card" in text:
        return "Gift Card Purchase"

    # Ride pass
    elif any(word in text for word in [
        "ride pass", "activation", "activate"
    ]):
        return "Ride Pass / Activation Issue"

    # Account support
    elif any(word in text for word in [
        "account", "identity", "login", "password"
    ]):
        return "Account Support"

    else:
        return "General Inquiry"


# Use available transcript/summary text
source_column = "AI Sumary" if "AI Sumary" in df.columns else "Transcription"

df["Customer_Issue"] = df[source_column].apply(extract_issue)

# Display results
print("\nCustomer Issue Classification:")
print(df[["call_id", "Customer_Issue"]].to_string(index=False))

# Save results
df.to_csv(
    "customer_issue_results.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nCustomer Issue Extraction Completed!")
