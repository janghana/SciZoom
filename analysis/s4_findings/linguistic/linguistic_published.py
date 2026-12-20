import json
import re
import os
import numpy as np
from collections import defaultdict
from scipy.stats import mannwhitneyu

SOURCE_FILE = "${WORKSPACE_ROOT}/data/SciZoom/SciZoom/scizoom_text_clean.jsonl"
OUTPUT_DIR = "${WORKSPACE_ROOT}/data/SciZoom/outputs"

FORMULAIC_PHRASES = [
    "delves into", "showcasing", "underscores", "leveraging",
    "a testament to", "a comprehensive", "in summary",
    "intricate", "pivotal", "noteworthy", "groundbreaking",
    "innovative", "holistic", "multifaceted", "commendable",
    "meticulous", "notably", "aligns with", "tapestry",
    "landscape", "realm", "encompasses", "in light of",
    "it is worth noting", "in the context of", "on the other hand",
    "plays a crucial role", "serves as a", "shed light on",
    "it is important to note", "a wide range of",
    "opens up new avenues", "paving the way",
    "offers valuable insights", "nuanced",
]

HEDGING_WORDS = [
    "may", "might", "could", "would", "should",
    "possibly", "perhaps", "probably", "likely",
    "suggest", "suggests", "suggested",
    "indicate", "indicates", "indicated",
    "appear", "appears", "appeared",
    "seem", "seems", "seemed",
    "tend", "tends", "tended",
    "approximately", "roughly", "about",
    "somewhat", "relatively", "fairly",
    "to some extent", "in part",
    "it is possible that", "it seems that",
    "it appears that", "it is likely that",
]

ASSERTIVE_WORDS = [
    "clearly", "obviously", "certainly", "definitely", "undoubtedly",
    "demonstrate", "demonstrates", "demonstrated",
    "prove", "proves", "proved", "proven",
    "establish", "establishes", "established",
    "confirm", "confirms", "confirmed",
    "show", "shows", "showed", "shown",
    "achieve", "achieves", "achieved",
    "outperform", "outperforms", "outperformed",
    "significantly", "substantially",
]

def is_pre_llm(venue: str, year: int) -> bool:
    venue_lower = venue.lower() if venue else ""
    if "iclr" in venue_lower and year in [2020, 2021, 2022, 2023]:
        return True
    if "neurips" in venue_lower and year in [2021, 2022]:
        return True
    return False

def count_phrases(text: str, phrase_list: list) -> int:
    text_lower = text.lower()
    total = 0
    for phrase in phrase_list:
        total += text_lower.count(phrase)
    return total

def count_words(text: str, word_list: list) -> int:
    text_lower = text.lower()
    total = 0
    for word in word_list:
        if ' ' in word:
            total += text_lower.count(word)
        else:
            total += len(re.findall(r'\b' + re.escape(word) + r'\b', text_lower))
    return total

def word_count(text: str) -> int:
    return len(text.split())

def main():
    print("Loading papers...")
    papers = []
    with open(SOURCE_FILE, 'r') as f:
        for line in f:
            d = json.loads(line)
            papers.append(d)
    print(f"Total papers: {len(papers)}")

    print("Computing linguistic metrics per paper...")
    records = []
    for p in papers:
        abstract = p.get('abstract', '') or ''
        if not abstract or len(abstract) < 50:
            continue

        venue = p.get('venue', '')
        year = p.get('year', 0)
        era = 'pre' if is_pre_llm(venue, year) else 'post'

        wc = word_count(abstract)
        if wc < 10:
            continue

        formulaic_count = count_phrases(abstract, FORMULAIC_PHRASES)
        hedging_count = count_words(abstract, HEDGING_WORDS)
        assertive_count = count_words(abstract, ASSERTIVE_WORDS)

        formulaic_freq = (formulaic_count / wc) * 1000
        hedging_freq = (hedging_count / wc) * 1000
        assertive_freq = (assertive_count / wc) * 1000

        records.append({
            'id': p['id'],
            'venue': venue,
            'year': year,
            'era': era,
            'word_count': wc,
            'formulaic_count': formulaic_count,
            'hedging_count': hedging_count,
            'assertive_count': assertive_count,
            'formulaic_freq': formulaic_freq,
            'hedging_freq': hedging_freq,
            'assertive_freq': assertive_freq,
        })

    print(f"Valid papers with abstracts: {len(records)}")

    print("\n" + "=" * 120)
    print("Table B / Table F — Per-venue Linguistic Breakdown (with sample sizes)")
    print("=" * 120)

    venues = ['NeurIPS', 'ICLR', 'ICML', 'EMNLP']

    venue_era = defaultdict(lambda: {'formulaic': [], 'hedging': [], 'assertive': []})
    for rec in records:
        key = (rec['venue'], rec['era'])
        venue_era[key]['formulaic'].append(rec['formulaic_freq'])
        venue_era[key]['hedging'].append(rec['hedging_freq'])
        venue_era[key]['assertive'].append(rec['assertive_freq'])

    print(f"\n{'Venue':<10} | {'Years':<12} | {'N(Pre)':<8} | {'N(Post)':<8} | "
          f"{'Form.Pre':<10} | {'Form.Post':<10} | {'Ratio':<8} | "
          f"{'Hedge.Pre':<10} | {'Hedge.Post':<10} | {'Decline%':<10}")
    print("-" * 120)

    venue_results = {}
    for venue in venues:
        pre_data = venue_era.get((venue, 'pre'), {'formulaic': [], 'hedging': [], 'assertive': []})
        post_data = venue_era.get((venue, 'post'), {'formulaic': [], 'hedging': [], 'assertive': []})

        n_pre = len(pre_data['formulaic'])
        n_post = len(post_data['formulaic'])

        if n_pre > 0 and n_post > 0:
            form_pre = np.mean(pre_data['formulaic'])
            form_post = np.mean(post_data['formulaic'])
            hedge_pre = np.mean(pre_data['hedging'])
            hedge_post = np.mean(post_data['hedging'])
            assert_pre = np.mean(pre_data['assertive'])
            assert_post = np.mean(post_data['assertive'])
            ratio = form_post / form_pre if form_pre > 0 else float('inf')
            decline = ((hedge_pre - hedge_post) / hedge_pre * 100) if hedge_pre > 0 else 0

            year_range = "2020-2025" if venue in ['NeurIPS', 'ICLR'] else "2023-2025"
            print(f"{venue:<10} | {year_range:<12} | {n_pre:<8} | {n_post:<8} | "
                  f"{form_pre:<10.3f} | {form_post:<10.3f} | {ratio:<8.2f}x | "
                  f"{hedge_pre:<10.3f} | {hedge_post:<10.3f} | {decline:<+10.1f}%")

            venue_results[venue] = {
                'n_pre': n_pre, 'n_post': n_post,
                'formulaic_pre': form_pre, 'formulaic_post': form_post,
                'hedging_pre': hedge_pre, 'hedging_post': hedge_post,
                'assertive_pre': assert_pre, 'assertive_post': assert_post,
                'formulaic_ratio': ratio,
                'hedging_decline_pct': decline,
            }
        elif n_post > 0:
            form_post = np.mean(post_data['formulaic'])
            hedge_post = np.mean(post_data['hedging'])
            year_range = "2023" if venue == 'EMNLP' else "2023-2025"
            print(f"{venue:<10} | {year_range:<12} | {'–':<8} | {n_post:<8} | "
                  f"{'–':<10} | {form_post:<10.3f} | {'–':<8} | "
                  f"{'–':<10} | {hedge_post:<10.3f} | {'–':<10}")
            venue_results[venue] = {
                'n_pre': 0, 'n_post': n_post,
                'formulaic_post': form_post,
                'hedging_post': hedge_post,
            }

    all_pre = [r for r in records if r['era'] == 'pre']
    all_post = [r for r in records if r['era'] == 'post']
    form_pre = np.mean([r['formulaic_freq'] for r in all_pre])
    form_post = np.mean([r['formulaic_freq'] for r in all_post])
    hedge_pre = np.mean([r['hedging_freq'] for r in all_pre])
    hedge_post = np.mean([r['hedging_freq'] for r in all_post])
    ratio_all = form_post / form_pre if form_pre > 0 else 0
    decline_all = ((hedge_pre - hedge_post) / hedge_pre * 100) if hedge_pre > 0 else 0
    print(f"{'Overall':<10} | {'2020-2025':<12} | {len(all_pre):<8} | {len(all_post):<8} | "
          f"{form_pre:<10.3f} | {form_post:<10.3f} | {ratio_all:<8.2f}x | "
          f"{hedge_pre:<10.3f} | {hedge_post:<10.3f} | {decline_all:<+10.1f}%")

    venue_results['Overall'] = {
        'n_pre': len(all_pre), 'n_post': len(all_post),
        'formulaic_pre': form_pre, 'formulaic_post': form_post,
        'hedging_pre': hedge_pre, 'hedging_post': hedge_post,
        'formulaic_ratio': ratio_all,
        'hedging_decline_pct': decline_all,
    }

    assert_pre = np.mean([r['assertive_freq'] for r in all_pre])
    assert_post = np.mean([r['assertive_freq'] for r in all_post])
    assert_change = ((assert_post - assert_pre) / assert_pre * 100) if assert_pre > 0 else 0
    print(f"\nAssertive word frequency: Pre={assert_pre:.3f}, Post={assert_post:.3f}, Change={assert_change:+.1f}%")

    print("\n" + "=" * 100)
    print("Table E — Mann-Whitney U Test results")
    print("=" * 100)

    pre_formulaic = [r['formulaic_freq'] for r in all_pre]
    post_formulaic = [r['formulaic_freq'] for r in all_post]
    pre_hedging = [r['hedging_freq'] for r in all_pre]
    post_hedging = [r['hedging_freq'] for r in all_post]

    u_form, p_form = mannwhitneyu(pre_formulaic, post_formulaic, alternative='two-sided')
    u_hedge, p_hedge = mannwhitneyu(pre_hedging, post_hedging, alternative='two-sided')

    n_total = len(pre_formulaic) + len(post_formulaic)
    from scipy.stats import norm
    z_form = norm.ppf(1 - p_form / 2) if p_form > 0 else float('inf')
    z_hedge = norm.ppf(1 - p_hedge / 2) if p_hedge > 0 else float('inf')
    r_form = z_form / np.sqrt(n_total) if n_total > 0 else 0
    r_hedge = z_hedge / np.sqrt(n_total) if n_total > 0 else 0

    print(f"\n{'Metric':<30} | {'U statistic':<18} | {'p-value':<15} | {'Effect size (r)':<15}")
    print("-" * 85)
    print(f"{'Formulaic phrase freq.':<30} | {u_form:<18.0f} | {p_form:<15.3e} | {r_form:<15.4f}")
    print(f"{'Hedging freq.':<30} | {u_hedge:<18.0f} | {p_hedge:<15.3e} | {r_hedge:<15.4f}")

    print("\n" + "=" * 100)
    print("Table E-2 — Per-venue Mann-Whitney U Test")
    print("=" * 100)
    print(f"\n{'Venue':<10} | {'Metric':<20} | {'U':<18} | {'p-value':<15}")
    print("-" * 70)

    per_venue_stats = {}
    for venue in ['NeurIPS', 'ICLR']:
        pre_form_v = [r['formulaic_freq'] for r in records if r['venue'] == venue and r['era'] == 'pre']
        post_form_v = [r['formulaic_freq'] for r in records if r['venue'] == venue and r['era'] == 'post']
        pre_hedge_v = [r['hedging_freq'] for r in records if r['venue'] == venue and r['era'] == 'pre']
        post_hedge_v = [r['hedging_freq'] for r in records if r['venue'] == venue and r['era'] == 'post']

        if len(pre_form_v) > 0 and len(post_form_v) > 0:
            u1, p1 = mannwhitneyu(pre_form_v, post_form_v, alternative='two-sided')
            u2, p2 = mannwhitneyu(pre_hedge_v, post_hedge_v, alternative='two-sided')
            print(f"{venue:<10} | {'Formulaic':<20} | {u1:<18.0f} | {p1:<15.3e}")
            print(f"{venue:<10} | {'Hedging':<20} | {u2:<18.0f} | {p2:<15.3e}")
            per_venue_stats[venue] = {
                'formulaic_U': u1, 'formulaic_p': p1,
                'hedging_U': u2, 'hedging_p': p2,
            }

    all_results = {
        'venue_breakdown': {},
        'overall_stats': {
            'formulaic_U': float(u_form), 'formulaic_p': float(p_form), 'formulaic_r': float(r_form),
            'hedging_U': float(u_hedge), 'hedging_p': float(p_hedge), 'hedging_r': float(r_hedge),
        },
        'per_venue_tests': {},
        'assertive': {
            'pre_freq': float(assert_pre),
            'post_freq': float(assert_post),
            'change_pct': float(assert_change),
        }
    }

    for venue, vr in venue_results.items():
        all_results['venue_breakdown'][venue] = {k: float(v) if isinstance(v, (int, float, np.floating)) else v
                                                  for k, v in vr.items()}

    for venue, vs in per_venue_stats.items():
        all_results['per_venue_tests'][venue] = {k: float(v) for k, v in vs.items()}

    output_file = os.path.join(OUTPUT_DIR, "task3_4_linguistic_results.json")
    with open(output_file, 'w') as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\nSaved: {output_file}")

if __name__ == "__main__":
    main()
