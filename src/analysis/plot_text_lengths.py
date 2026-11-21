import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WORK_DIR = os.path.join(BASE_DIR, "work_dir")
TEXT_DIR = os.path.join(WORK_DIR, "pdf_text")
OUTPUT_IMAGE = os.path.join(WORK_DIR, "text_length_distribution.png")
BUCKET_SIZE = 100  # words
MAX_DISPLAY_BUCKET = 150  # show up to 15,000 words, rest grouped as overflow

def main():
    lengths = []
    for name in sorted(os.listdir(TEXT_DIR)):
        if not name.lower().endswith(".txt"):
            continue
        path = os.path.join(TEXT_DIR, name)
        with open(path, encoding="utf-8", errors="ignore") as f:
            lengths.append(len(f.read().split()))

    if not lengths:
        print(f"No text files found in {TEXT_DIR}")
        return

    buckets = {}
    overflow_count = 0
    for length in lengths:
        if length >= MAX_DISPLAY_BUCKET * BUCKET_SIZE:
            overflow_count += 1
            continue
        bucket = (length // BUCKET_SIZE) * BUCKET_SIZE
        buckets[bucket] = buckets.get(bucket, 0) + 1

    edges = list(range(0, MAX_DISPLAY_BUCKET * BUCKET_SIZE, BUCKET_SIZE))
    counts = [buckets.get(b, 0) for b in edges]
    labels = [str(b) for b in edges]
    if overflow_count:
        labels.append(f">={MAX_DISPLAY_BUCKET * BUCKET_SIZE}")
        counts.append(overflow_count)

    fig, ax = plt.subplots(figsize=(20, 6))
    bars = ax.bar(range(len(counts)), counts, color="#4C72B0", edgecolor="black", width=0.8)

    for bar, count in zip(bars, counts):
        if count:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), str(count),
                    ha="center", va="bottom", fontsize=5, rotation=90)

    ax.set_xlabel(f"Text length bucket ({BUCKET_SIZE} words)")
    ax.set_ylabel("Number of PDFs")
    ax.set_title(f"Distribution of extracted PDF text lengths ({len(lengths)} files)")

    ticks = list(range(0, len(labels), 10))
    if len(labels) - 1 not in ticks:
        ticks.append(len(labels) - 1)
    ax.set_xticks(ticks)
    ax.set_xticklabels([labels[i] for i in ticks], rotation=90, fontsize=7)
    ax.margins(x=0.005)
    fig.tight_layout()
    fig.savefig(OUTPUT_IMAGE, dpi=150)
    plt.close(fig)
    print(f"Saved diagram with {len(lengths)} files -> {OUTPUT_IMAGE}")

if __name__ == "__main__":
    main()