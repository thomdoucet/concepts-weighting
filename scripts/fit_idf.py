import os
import sys
import json
import re
import tqdm
import pysolr
from collections import Counter
import spacy

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from ponderation_concept.config.settings import SOLR_URL, SOLR_COLLECTION, FREQS_PATH
from ponderation_concept.service.utils.nlp import simple_tokenize

def get_all_activities():
    try:
        print(f"Connecting to Solr at {SOLR_URL}/{SOLR_COLLECTION}...")
        activities_client = pysolr.Solr(
            os.path.join(SOLR_URL, SOLR_COLLECTION)
        )

        total_hits = activities_client.search("*:*").hits
        print(f"Total activities in collection: {total_hits}")

        all_activities = []
        batch_size = 10000
        start = 0

        with tqdm.tqdm(total=total_hits, desc="Fetching activities") as pbar:
            while start < total_hits:
                results = activities_client.search(
                    "*:*",
                    start=start,
                    rows=batch_size,
                    fl="activity_t",
                )

                for doc in results.docs:
                    if "activity_t" in doc:
                        if isinstance(doc["activity_t"], list):
                            all_activities.extend(doc["activity_t"])
                        else:
                            all_activities.append(doc["activity_t"])

                pbar.update(len(results.docs))
                start += batch_size

                if len(results.docs) == 0:
                    break
                
        print(f"Fetch complete. Retrieved {len(all_activities)} activities.")
        return all_activities

    except Exception as e:
        print(f"Error fetching activities: {str(e)}")
        raise

def build_raw_counter(corpus):
    """
    Step 1: Raw count of all words (without lemmatization)
    """
    if isinstance(corpus, str):
        corpus = [corpus]

    counter = Counter()
    print("Building raw counter...")
    for text in tqdm.tqdm(corpus, desc="Tokenizing"):
        tokens = simple_tokenize(text)
        counter.update(tokens)
       
    print(f"✅ Raw count complete ({len(counter)} unique words)")
    return counter

def lemmatize_unique_words(counter, nlp):
    """
    Step 2: Lemmatize only unique words and aggregate frequencies.
    """
    unique_words = list(counter.keys())
    lemmas = {}

    print("Lemmatizing unique words...")
    for doc in nlp.pipe(unique_words, batch_size=5000):
        for token in doc:
            lemma = token.lemma_
            word = token.text
            lemmas[word] = lemma

    # Merge frequencies by lemma
    lemma_counter = Counter()
    for word, count in counter.items():
        lemma = lemmas.get(word, word)
        lemma_counter[lemma] += count

    print(f"✅ Lemmatization complete ({len(lemma_counter)} unique lemmas)")
    return lemma_counter

def normalize_and_save(counter, output_path):
    total = sum(counter.values())
    freqs = {w: c / total for w, c in counter.items()}

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(freqs, f)

    print(f"✅ Normalized frequencies saved to {output_path} ({len(freqs)} lemmas)")
    return freqs

def main():
    # 1. Fetch Data
    try:
        all_activities = get_all_activities()
    except Exception as e:
        print("Failed to fetch data from Solr. Exiting.")
        return

    # 2. Load Spacy
    print("Loading Spacy...")
    try:
        nlp = spacy.load("en_core_web_sm", disable=["ner", "parser", "textcat"])
    except OSError:
        from spacy.cli import download
        download("en_core_web_sm")
        nlp = spacy.load("en_core_web_sm", disable=["ner", "parser", "textcat"])

    # 3. Process
    raw_counter = build_raw_counter(all_activities)
    lemma_counter = lemmatize_unique_words(raw_counter, nlp)
    normalize_and_save(lemma_counter, FREQS_PATH)

if __name__ == "__main__":
    main()
