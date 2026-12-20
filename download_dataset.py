from datasets import load_dataset


# Load the first 1000 stories
dataset = load_dataset(
    "roneneldan/TinyStories",
    split="train[:1000]"
)

# Combine stories into one text corpus
all_stories = []

for sample in dataset:

    story = sample["text"].strip()

    if story:
        all_stories.append(story)


# Save the corpus
output_path = "data/tinystories.txt"

with open(output_path, "w", encoding="utf-8") as file:

    file.write("\n\n".join(all_stories))


# Display dataset statistics
with open(output_path, "r", encoding="utf-8") as file:
    text = file.read()

print("Dataset downloaded successfully!")
print("Number of stories:", len(all_stories))
print("Total characters:", len(text))
print("File size:", len(text.encode("utf-8")) / (1024 * 1024), "MB")