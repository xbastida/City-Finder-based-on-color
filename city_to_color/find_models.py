from openai import OpenAI

# PASTE YOUR KEY HERE
QUBRID_API_KEY = "k_9f756216ab20.E61zwB50HTAVdYd3dY4BSEMpHn9JGm4lCnys0PvvGkuMXxKrMZo9Nw"

client = OpenAI(
    api_key=QUBRID_API_KEY,
    base_url="https://platform.qubrid.com/api/v1/qubridai"
)

print("Contacting Qubrid to get the model list...")

try:
    models = client.models.list()
    print("\n✅ SUCCESS! Here are the exact Model IDs you can use:")
    print("----------------------------------------------------")
    for m in models:
        # We only care about Vision (VL) models or Qwen models
        if "qwen" in m.id.lower() or "vl" in m.id.lower():
            print(f"👉 {m.id}")
    print("----------------------------------------------------")
    print("Copy one of the lines above (without the emoji) into your main script!")

except Exception as e:
    print(f"❌ Error: {e}")