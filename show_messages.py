import pandas as pd

pd.set_option('display.max_colwidth', None)
df = pd.read_csv('data/processed/comparison_mistral_vs_groq.csv')

for sub_id in df['subscriber_id'].unique():
    subset = df[df['subscriber_id'] == sub_id]
    print(f"\n=== Client {sub_id} ===")
    for _, row in subset.iterrows():
        print(f"[{row['provider'].upper()}] {row['message']}")
