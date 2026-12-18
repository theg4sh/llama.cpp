#include "common.h"
#include "log.h"
#include "ngram-map.h"

#include <algorithm>
#include <cstdint>
#include <type_traits>
#include <utility>

// prime number used for LCG hash function (32 bit), it is near (sqrt(5) - 1)/2 * 2^32.
#define LCG_FACTOR 2654435761UL

// Compute the LCG hash of a n-gram of size len at offset start.
static uint32_t common_ngram_map_hash(const llama_tokens & tokens, size_t start, size_t len) {
    uint32_t hash = 0;
    for (size_t i = 0; i < len; ++i) {
        hash = hash * LCG_FACTOR + tokens[start + i];
    }
    return hash;
}

// n-gram simple
//

/**
 * Perform speculative generation using the model's own token history.
 * Searches for a matching pattern in the token history and returns draft tokens.
 *
 * @param state     Current state of this implementation
 * @param tokens    Token history to search in
 * @param sampled   Last sampled token
 * @return Vector of draft tokens, empty if no matching pattern is found
 */
llama_tokens common_ngram_simple_draft(
        const common_ngram_simple_config & config,
        const llama_tokens & tokens, llama_token sampled) {

    // Simple implementation of self-speculative decoding without a draft model.
    //
    const size_t cur_len = tokens.size();

    const size_t n_draft_min = config.size_ngram; // size of n-gram to lookup in token history
    const size_t n_draft_max = config.size_mgram; // the m-gram following the found n-gram is used for draft

    // vector for tokens we want to verify.
    // return empty vector if there is no match.
    llama_tokens draft_tokens;

    // We need at least n_draft_min + n_draft_max + 1 tokens.
    if (cur_len <= static_cast<size_t>(n_draft_min + n_draft_max + 1)) {
        return draft_tokens;
    }

    // pattern search
    llama_tokens pattern;
    pattern.reserve(n_draft_min);
    for (size_t j = cur_len - n_draft_min + 1; j < cur_len; ++j) {
        pattern.push_back(tokens[j]);
    }
    pattern.push_back(sampled); // add the last token to the pattern

    size_t match_pos = 0; // we ignore position 0, position 0 == no match
                          // search backwards, but skip the current match (we are currently there)
    for (size_t j = cur_len - n_draft_min - 1; j > 0; --j) {
        bool match = true;
        for (size_t k = 0; k < pattern.size(); ++k) {
            if (tokens[j + k] != pattern[k]) {
                match = false;
                break;
            }
        }
        if (match) {
            match_pos = j;
            break;
        }
    }
    if (match_pos == 0) {
        return draft_tokens;
    }

    const size_t copy_max = std::min(
            n_draft_max,
            cur_len - (match_pos + n_draft_min)
            );
    if (copy_max < n_draft_min) {
        return draft_tokens;
    }
    LOG_DBG("%s: #tokens = %zu: found matching pattern at pos %zu, length %zu, draft length %zu\n",
            __func__, cur_len,
            match_pos, pattern.size(), copy_max);

    draft_tokens.reserve(copy_max);
    for (size_t j = 0; j < copy_max; ++j) {
        draft_tokens.push_back(tokens[match_pos + n_draft_min + j]);
    }
    return draft_tokens;
}


// n-gram map
//

static constexpr size_t ngram_ways = std::extent<decltype(common_ngram_map_bucket::slots)>::value;
static constexpr size_t ngram_max_buckets = 1 << 16;

static size_t ngram_bucket(uint32_t hash, size_t buckets) {
    return (hash ^ (hash >> 16)) & (buckets - 1);
}

static void ngram_grow(common_ngram_map & map, const llama_tokens & tokens, size_t count) {
    // At most two keys per bucket on average until the size cap.
    size_t buckets = std::max<size_t>(16, map.keys.size());
    while (buckets < ngram_max_buckets && buckets*2 < count) {
        buckets *= 2;
    }
    if (buckets == map.keys.size()) {
        return;
    }

    if (map.keys.empty()) {
        map.keys.resize(buckets);
        if (!map.key_only) {
            map.values.resize(buckets*ngram_ways);
        }
        return;
    }

    auto keys = std::move(map.keys);
    auto values = std::move(map.values);
    map.keys.assign(buckets, {});
    if (!map.key_only) {
        map.values.assign(buckets*ngram_ways, {});
    }
    for (size_t i = 0; i < keys.size(); ++i) {
        for (size_t j = 0; j < ngram_ways; ++j) {
            const auto & key = keys[i].slots[j];
            if (!key.hits) {
                break;
            }
            // Power-of-two growth splits each old bucket without merging it with another.
            const size_t dst = ngram_bucket(common_ngram_map_hash(tokens, key.pos, map.size_key), buckets);
            auto & slots = map.keys[dst].slots;
            for (size_t k = 0; k < ngram_ways; ++k) {
                if (!slots[k].hits) {
                    slots[k] = key;
                    if (!map.key_only) {
                        map.values[dst*ngram_ways + k] = values[i*ngram_ways + j];
                    }
                    break;
                }
            }
        }
    }
}

static void ngram_index(common_ngram_map & map, const llama_tokens & tokens, size_t pos) {
    const size_t n = map.size_key;
    const size_t m = map.size_value;
    const size_t bucket = ngram_bucket(common_ngram_map_hash(tokens, pos, n), map.keys.size());
    for (size_t i = 0; i < ngram_ways; ++i) {
        auto & key = map.keys[bucket].slots[i];
        if (!key.hits) {
            key = { (uint32_t) pos, 0, map.size_value };
        } else if (!std::equal(tokens.data() + pos, tokens.data() + pos + n, tokens.data() + key.pos)) {
            continue;
        }
        if (key.hits == UINT16_MAX) {
            return;
        }
        ++key.hits;
        if (map.key_only) {
            // Prefer the latest complete prompt occurrence over generated text.
            if (pos + n + m <= map.prompt_size) {
                key.pos = pos;
            }
            return;
        }

        for (auto & value : map.values[bucket*ngram_ways + i]) {
            if (!value.hits) {
                value = { (uint32_t) (pos + n), 1, map.size_value };
                break;
            }
            if (std::equal(tokens.data() + pos + n, tokens.data() + pos + n + m, tokens.data() + value.pos)) {
                ++value.hits;
                break;
            }
        }
        return;
    }
}

void common_ngram_map_begin(common_ngram_map & map, const llama_tokens & tokens) {
    // Slots refer to history positions. A new prompt can replace even an equal-length history.
    map.keys.clear();
    map.values.clear();
    map.prompt_size = map.history_size = tokens.size();
    map.next_key = 0;
    map.draft_limit = map.size_value;
    map.poor_drafts = 0;
    map.last_key = SIZE_MAX;
}

void common_ngram_map_draft(common_ngram_map & map, const llama_tokens & inp, llama_token sampled, llama_tokens & draft, int32_t n_max) {
    map.last_key = SIZE_MAX;
    if (inp.size() < map.history_size) {
        common_ngram_map_begin(map, inp);
    }
    map.history_size = inp.size();
    const size_t n = map.size_key;
    const size_t m = map.size_value;
    if (!n || !m || inp.size() < n + m) {
        return;
    }
    GGML_ASSERT(inp.size() < UINT32_MAX);

    const size_t count = inp.size() - n - m + 1;
    // Reserve for the full history and sampled token, including keys still awaiting a continuation.
    ngram_grow(map, inp, inp.size() + 1);
    for (; map.next_key < count; ++map.next_key) {
        ngram_index(map, inp, map.next_key);
    }

    // The last token of the lookup key has not been appended to inp yet.
    const size_t start = inp.size() - (n - 1);
    const uint32_t hash = common_ngram_map_hash(inp, start, n - 1)*LCG_FACTOR + sampled;
    const size_t bucket = ngram_bucket(hash, map.keys.size());
    for (size_t i = 0; i < ngram_ways; ++i) {
        const auto & key = map.keys[bucket].slots[i];
        if (!key.hits) {
            return;
        }
        if (key.hits < map.min_hits || inp[key.pos + n - 1] != sampled ||
                !std::equal(inp.begin() + start, inp.end(), inp.begin() + key.pos)) {
            continue;
        }

        size_t pos = key.pos + n;
        uint16_t limit = key.limit;
        if (!map.key_only) {
            const auto & values = map.values[bucket*ngram_ways + i];
            const auto best = std::max_element(values.begin(), values.end(), [](const auto & a, const auto & b) {
                return a.hits < b.hits;
            });
            if (best->hits < 2*(key.hits - best->hits)) {
                return;
            }
            pos = best->pos;
            limit = best->limit;
            map.last_value = best - values.begin();
        }
        map.last_key = bucket*ngram_ways + i;
        map.last_size = std::min(limit, map.draft_limit);
        // Measure acceptance against the number of tokens the caller can verify.
        if (n_max > 0) {
            map.last_size = std::min<int32_t>(map.last_size, n_max);
        }
        draft.insert(draft.end(), inp.begin() + pos, inp.begin() + pos + map.last_size);
        return;
    }
}

void common_ngram_map_accept(common_ngram_map & map, uint16_t n_accepted) {
    if (map.last_key == SIZE_MAX) {
        return;
    }
    auto & slot = map.key_only ? map.keys[map.last_key/ngram_ways].slots[map.last_key%ngram_ways]
                               : map.values[map.last_key][map.last_value];
    // A single bad match should not shorten drafts for unrelated keys.
    if (2*n_accepted >= map.last_size) {
        map.poor_drafts = 0;
    } else {
        map.poor_drafts = std::min<int>(3, map.poor_drafts + 1);
        if (map.poor_drafts == 3) {
            map.draft_limit = std::max<int>(1, map.draft_limit/2);
        }
    }

    // Keep a one-token probe after rejection. A successful probe can grow again.
    if (n_accepted >= map.last_size) {
        const uint16_t next = std::min<int>(map.size_value, 2*map.last_size);
        slot.limit = std::max(slot.limit, next);
        map.draft_limit = std::min<int>(map.size_value, 2*map.draft_limit);
    } else {
        slot.limit = std::max<uint16_t>(1, n_accepted);
    }
    map.last_key = SIZE_MAX;
}
