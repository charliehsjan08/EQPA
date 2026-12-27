from datasets import load_dataset

dataset_path = "/home/extoozpic/Desktop/datasets/wikitext-2-raw-v1"

# Download the complete dataset
dataset = load_dataset(
    "Salesforce/wikitext",
    "wikitext-2-raw-v1"
)

# Save all splits to the specified directory
dataset.save_to_disk(dataset_path)

print(dataset)
print("WikiText-2 download complete.")