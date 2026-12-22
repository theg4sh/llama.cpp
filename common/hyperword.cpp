#include "hyperword.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string_view>
#include <stdexcept>
#include <utility>

namespace {

constexpr uint32_t window = common_hyperword_prompt::window;
static_assert(common_params_speculative_hyperword::max_history <= UINT16_MAX, "hyperword positions must fit in 16 bits");
static_assert(window <= 0x7fff, "hyperword draft limits must fit in 15 bits");

struct word {
    int32_t id;
    uint16_t width;
    uint16_t distance;
};

struct pair_key {
    int32_t left;
    int32_t right;
};

struct phrase {
    uint32_t start = 0;
    uint32_t width = 0;
    uint32_t words = 0;
};

static uint32_t pair_hash(int32_t left, int32_t right) {
    const uint32_t hash = uint32_t(left) * 0x9e3779b1u + uint32_t(right) * 0x85ebca77u;
    return hash ^ (hash >> 16);
}

// The prompt codec and the persistent drafter use the same ordered joins.
struct scanner {
    uint16_t * first_end;
    pair_key * keys;
    word * stack;
    uint32_t mask;
    uint32_t depth;

    template <typename OnJoin>
    void push(llama_token id, uint32_t end, OnJoin on_join) {
        word w = { id, 1, 0 };
        while (depth > 0) {
            const word a = stack[depth - 1];
            uint32_t slot = pair_hash(a.id, w.id) & mask;
            while (first_end[slot] && (keys[slot].left != a.id || keys[slot].right != w.id)) {
                slot = (slot + 1) & mask;
            }
            if (!first_end[slot]) {
                first_end[slot] = uint16_t(end);
                keys[slot] = { a.id, w.id };
                break;
            }

            --depth;
            w = { -1 - int32_t(slot), uint16_t(a.width + w.width), uint16_t(end - first_end[slot]) };
            on_join(end - w.width, w.width);
        }
        stack[depth++] = w;
    }
};

static phrase scan(const llama_token * tokens, uint32_t n, llama_token last, llama_token * packed) {
    constexpr uint32_t slots = 2 * window;
    static_assert((slots & (slots - 1)) == 0, "power of two required");
    uint16_t first_end[slots] = {};
    pair_key keys[slots];
    word stack[window];
    scanner s = { first_end, keys, stack, slots - 1, 0 };
    phrase best;

    for (uint32_t i = 0; i < n; ++i) {
        s.push(tokens[i], i + 1, [&](uint32_t start, uint16_t width) {
            if (!packed && start >= 2 && width >= best.width && tokens[start - 2] == tokens[n - 1] && tokens[start - 1] == last) {
                best = { start, width };
            }
        });
    }

    if (packed) {
        for (uint32_t i = 0; i < s.depth; ++i) {
            const word w = stack[i];
            packed[i] = w.id >= 0 ? w.id : -int32_t((w.distance - 1) * window + w.width);
        }
    }
    best.words = s.depth;
    return best;
}

} // namespace

void common_hyperword_prompt::assign(llama_tokens tokens, bool compress) {
    count = tokens.size();
    if (!compress || std::any_of(tokens.begin(), tokens.end(), [](llama_token t) { return t < 0; })) {
        data = std::move(tokens);
        return;
    }

    size_t written = 0;
    for (size_t i = 0; i < count; ) {
        const uint32_t n = std::min<size_t>(window, count - i);
        written += scan(tokens.data() + i, n, LLAMA_TOKEN_NULL, tokens.data() + written).words;
        i += n;
    }
    if (written < count) {
        tokens.resize(written);
        tokens.shrink_to_fit();
    }
    data = std::move(tokens);
}

void common_hyperword_prompt::clear() {
    count = 0;
    data.clear();
}

const llama_tokens & common_hyperword_prompt::expand() {
    if (data.size() == count) {
        return data;
    }
    llama_tokens tokens;
    tokens.reserve(count);
    for (const llama_token w : data) {
        if (w >= 0) {
            tokens.push_back(w);
            continue;
        }
        const uint32_t bits = uint32_t(-1 - w);
        const uint32_t distance = bits / window + 1;
        const uint32_t width = bits % window + 1;
        GGML_ASSERT(distance <= tokens.size() && width <= count - tokens.size());
        for (uint32_t i = 0; i < width; ++i) {
            tokens.push_back(tokens[tokens.size() - distance]);
        }
    }
    GGML_ASSERT(tokens.size() == count);
    data = std::move(tokens);
    return data;
}

void common_hyperword_prompt::draft(const llama_tokens & prompt, llama_token last, int32_t budget, llama_tokens & result) {
    if (budget <= 0 || last < 0 || prompt.size() < 4) {
        return;
    }
    const uint32_t n = std::min<size_t>(window, prompt.size());
    const llama_token * tokens = prompt.data() + (prompt.size() - n);
    if (std::any_of(tokens, tokens + n, [](llama_token t) { return t < 0; })) {
        return;
    }
    const phrase best = scan(tokens, n, last, nullptr);
    const uint32_t len = std::min<uint32_t>(best.width, budget);
    result.insert(result.end(), tokens + best.start, tokens + best.start + len);
}

struct common_hyperword_dictionary::state {
    struct match {
        uint16_t start;
        uint16_t width;
        uint16_t latest;
        uint16_t limit : 15;
        uint16_t skip  : 1;
    };

    uint32_t history;
    uint16_t n_prompt = 0;
    bool adaptive;
    bool primed = false;
    int32_t ceiling;

    size_t origin = 0;
    llama_tokens tokens;
    std::vector<uint16_t> first_end;
    std::vector<pair_key> keys;
    std::vector<word> stack;
    std::vector<match> contexts;
    std::vector<uint16_t> previous; // Earlier start for the same pair. Only links from live contexts are reachable.
    uint32_t depth = 0;

    static constexpr int max_period = 128;
    llama_token pattern[max_period]; // An extended draft has no contiguous source. Save it for feedback.
    match sent = {};
    llama_token sampled = LLAMA_TOKEN_NULL;
    int32_t accepted = -1;

    state(const common_params_speculative_hyperword & params, int32_t cap) :
        history(params.history), adaptive(params.adaptive), ceiling(std::clamp(cap, 0, common_hyperword_prompt::window)) {
        if (params.history < params.min_history || params.history > params.max_history) {
            throw std::invalid_argument("hyperword history is out of range");
        }
    }

    match & lookup(llama_token left, llama_token right) {
        const uint32_t mask = uint32_t(contexts.size() - 1);
        uint32_t slot = pair_hash(left, right) & mask;
        while (contexts[slot].start) {
            const uint32_t start = contexts[slot].start;
            if (tokens[start - 2] == left && tokens[start - 1] == right) {
                break;
            }
            slot = (slot + 1) & mask;
        }
        return contexts[slot];
    }

    void rebuild(size_t start) {
        // A push inserts at most one pair. Each context has a distinct start in the retained history.
        if (stack.empty()) {
            uint32_t slots = 1;
            while (slots < 2 * history) {
                slots *= 2;
            }
            tokens.reserve(history);
            stack.resize(history);
            keys.resize(slots);
            first_end.resize(slots);
            contexts.resize(slots);
            previous.resize(history);
        } else {
            std::fill(first_end.begin(), first_end.end(), 0);
            std::fill(contexts.begin(), contexts.end(), match{});
        }
        tokens.clear();
        depth = 0;
        origin = start;
    }

    void append(const llama_tokens & prompt) {
        const uint32_t first = uint32_t(tokens.size());
        tokens.insert(tokens.end(), prompt.begin() + origin + first, prompt.end());
        scanner s = { first_end.data(), keys.data(), stack.data(), uint32_t(keys.size() - 1), depth };
        for (uint32_t i = first; i < tokens.size(); ++i) {
            // Index each continuation once it has enough committed IDs for a full draft.
            if (i + 1 >= uint32_t(ceiling) + 2) {
                const uint16_t pos = uint16_t(i + 1 - ceiling);
                match & rule = lookup(tokens[pos - 2], tokens[pos - 1]);
                if (!rule.start) {
                    rule.start = pos;
                }
                previous[pos] = rule.latest;
                rule.latest = pos;
            }

            s.push(tokens[i], i + 1, [&](uint32_t start, uint16_t width) {
                if (start >= 2) {
                    match & best = lookup(tokens[start - 2], tokens[start - 1]);
                    if (width >= best.width) {
                        best.start = uint16_t(start);
                        best.width = width;
                    }
                }
            });
        }
        depth = s.depth;
    }

    bool aligned_edit(int pos, int score) const {
        constexpr int max_gap = 3;
        constexpr int span = 12;
        const int left  = pos - score;
        const int right = int(tokens.size()) + 1 - score;

        // Leave the entire older continuation before the current fragment.
        if (right - max_gap - span < pos + ceiling) {
            return false;
        }
        for (int a = 1; a <= max_gap && left - a >= span; ++a) {
            const auto older = tokens.data() + left - a - span;
            for (int b = 1; b <= max_gap; ++b) {
                if (std::equal(older, older + span, tokens.data() + right - b - span)) {
                    return true;
                }
            }
        }
        return false;
    }

    void select(uint16_t budget) {
        // Rank recent occurrences by matching left context. The sampled ID is outside tokens.
        struct source {
            uint16_t pos = 0;
            uint16_t score = 0;
        };
        source best, second;
        uint16_t pos = sent.latest;
        for (int i = 0; i < 8 && pos; ++i) {
            uint16_t score = 2;
            while (score < 32 && score < pos && tokens[pos - score - 1] == tokens[tokens.size() - score]) {
                ++score;
            }
            if (score > best.score) {
                second = best;
                best = { pos, score };
            } else if (score > second.score) {
                second = { pos, score };
            }
            pos = previous[pos];
        }

        // Overlapping copies of a run do not give two independent examples.
        if (!second.pos || std::abs(int(best.pos) - int(second.pos)) < ceiling) {
            sent.width = std::min(sent.width, budget);
        } else {
            // A shared prefix can cross join boundaries. Stop at the first disagreement.
            sent.start = best.pos;
            sent.width = 0;
            while (sent.width < budget && tokens[best.pos + sent.width] == tokens[second.pos + sent.width]) {
                ++sent.width;
            }
        }

        extend(budget);

        if (sent.width == budget || best.pos + ceiling > n_prompt) {
            return;
        }

        // A distinctive suffix can resume a copy after a short replacement.
        const bool exact = best.score >= 16 && best.score >= second.score + 4;
        const bool edit  = best.score >= 4 && best.score < 16 && best.score >= second.score + 2 && aligned_edit(best.pos, best.score);
        const auto prior = proposal();
        if ((exact || edit) && std::equal(prior, prior + sent.width, tokens.data() + best.pos)) {
            sent.start = best.pos;
            sent.width = budget;
        }
    }

    // The sample follows the retained IDs. Only the two older windows supply literal continuations.
    bool aligned(int end, int period, int span) const {
        int changes = 0;
        for (int j = 1; j <= span; ++j) {
            const int pos = end - j;
            if (tokens[pos - 2*period] != tokens[pos - period]) {
                if (++changes > span/5) {
                    return false;
                }
            } else if (tokens[pos - period] != (j == 1 ? sampled : tokens[pos])) {
                return false;
            }
        }
        return true;
    }

    llama_token resolve(int end, int period, int span, int offset) const {
        const llama_token a = tokens[end - 2*period + offset];
        const llama_token b = tokens[end -   period + offset];
        if (a == b) {
            return a;
        }

        // Reuse a changed field only when all earlier occurrences of (a, b) agree on its current value.
        llama_token value = LLAMA_TOKEN_NULL;
        for (int j = 1; j <= span && offset + j < period; ++j) {
            const int pos = end - j;
            if (tokens[pos - 2*period] == a && tokens[pos - period] == b) {
                const llama_token current = j == 1 ? sampled : tokens[pos];
                if (value != LLAMA_TOKEN_NULL && value != current) {
                    return LLAMA_TOKEN_NULL;
                }
                value = current;
            }
        }
        return value;
    }

    void extend(int budget) {
        if (sent.width >= budget) {
            return;
        }

        const int end = int(tokens.size()) + 1;
        for (int period = std::max(8, sent.width + 2); period <= max_period; ++period) {
            const int span = std::min(period, 32);
            if (end < 2*period + span) {
                break;
            }
            if (!aligned(end, period, span)) {
                continue;
            }

            // Keep the entire original draft. Stop before a source would reach the sample.
            int i = 0;
            for (; i < std::min(budget, period - 1); ++i) {
                const llama_token id = resolve(end, period, span, i);
                if (id == LLAMA_TOKEN_NULL || (i < sent.width && tokens[sent.start + i] != id)) {
                    break;
                }
                pattern[i] = id;
            }
            if (i > sent.width) {
                sent.start = 0;
                sent.width = uint16_t(i);
                return;
            }
        }
    }

    const llama_token * proposal() const {
        return sent.start ? tokens.data() + sent.start : pattern;
    }

    void feedback(const llama_tokens & prompt, size_t end) {
        if (!adaptive || accepted < 0 || !sent.width || end >= prompt.size() || prompt[end] != sampled) {
            return;
        }
        // Check the committed IDs. A checkpoint replay can include a target correction in the count.
        int32_t verified = 0;
        while (verified < accepted && end + 1 + verified < prompt.size() &&
                proposal()[verified] == prompt[end + 1 + verified]) {
            ++verified;
        }
        match & rule = lookup(tokens.back(), sampled);
        // An aligned repeat can extend a context that has no dictionary entry yet.
        if (!rule.start) {
            return;
        }
        rule.limit = uint16_t(verified == sent.width ? std::min(ceiling, sent.limit + 1) : std::max(1, (sent.limit + verified) / 2));
        rule.skip = verified == 0;
    }

    void reset() {
        tokens.clear();
        n_prompt = 0;
        sent = {};
        accepted = -1;
    }

    size_t update(const llama_tokens & prompt, bool warmup) {
        // Use the same suffix for prompt warmup, resumed requests and lazy drafting.
        const size_t stride = std::max(1u, history / 8);
        const size_t start = prompt.size() <= history ? 0 : (prompt.size() - history + stride - 1) / stride * stride;
        const size_t end = origin + tokens.size();
        const bool reuse = start == origin && !tokens.empty() && end <= prompt.size() &&
            std::equal(tokens.begin(), tokens.end(), prompt.begin() + origin);
        const size_t first = reuse ? end : start;
        if (!ceiling || prompt.empty() || std::any_of(prompt.begin() + first, prompt.end(), [](llama_token t) { return t < 0; })) {
            primed = primed || warmup;
            reset();
            return 0;
        }

        // A reset can clear the dictionary in the middle of generation. Allow only one implicit warmup.
        if (warmup || !primed) {
            primed = true;
            n_prompt = uint16_t(prompt.size() - start);
        } else if (!reuse) {
            const size_t dropped = start - std::min(start, origin);
            if (dropped > 0 && dropped < n_prompt &&
                    std::equal(tokens.begin() + dropped, tokens.begin() + n_prompt, prompt.begin() + start)) {
                n_prompt = uint16_t(n_prompt - dropped);
            } else {
                n_prompt = 0;
            }
        }

        if (!reuse) {
            rebuild(start);
        } else if (!warmup) {
            feedback(prompt, end);
        } else if (adaptive) {
            for (auto & rule : contexts) {
                rule.limit = 0;
                rule.skip = false;
            }
        }
        accepted = -1;
        sent = {};
        if (first < prompt.size()) {
            append(prompt);
        }
        return tokens.size();
    }
};

common_hyperword_dictionary::common_hyperword_dictionary(const common_params_speculative_hyperword & params, int32_t ceiling)
    : dict(new state(params, ceiling)) {}

common_hyperword_dictionary::common_hyperword_dictionary(common_hyperword_dictionary &&) noexcept = default;
common_hyperword_dictionary::~common_hyperword_dictionary() = default;

size_t common_hyperword_dictionary::warmup(const llama_tokens & prompt) {
    return dict->update(prompt, true);
}

void common_hyperword_dictionary::accept(uint16_t accepted) {
    dict->accepted = std::min(accepted, dict->sent.width);
}

void common_hyperword_dictionary::draft(const llama_tokens & prompt, llama_token last, int32_t budget, llama_tokens & result, int32_t minimum) {
    state & d = *dict;
    if (budget <= 0 || last < 0 || prompt.size() < 4) {
        d.reset();
        return;
    }
    if (!d.update(prompt, false)) {
        return;
    }
    state::match & rule = d.lookup(prompt.back(), last);
    if (rule.skip) {
        // After a complete miss, skip only the next occurrence of this context.
        rule.skip = false;
        return;
    }
    d.sent = rule;
    if (!d.sent.limit) {
        d.sent.limit = uint16_t(d.ceiling);
    }
    const uint16_t limit = uint16_t(std::min<int32_t>(d.sent.limit, budget));
    d.sampled = last;
    d.select(limit);
    if (d.sent.width < minimum) {
        // A corpus fallback can receive feedback for this step.
        d.sent = {};
        return;
    }
    const auto source = d.proposal();
    result.insert(result.end(), source, source + d.sent.width);
}

namespace {

// Slots store the offset immediately after the key. Zero therefore denotes an empty slot.
using offsets = std::vector<uint32_t>;

static size_t table_size(size_t count) {
    size_t cap = 1;
    while (cap / 2 < count) {
        if (cap > offsets().max_size() / 2) {
            throw std::length_error("hyperword corpus index too large");
        }
        cap *= 2;
    }
    return cap;
}

static size_t find_slot(const offsets & slots, const llama_tokens & data, const llama_token * key, size_t n) {
    uint64_t hash = 0;
    for (size_t j = 0; j < n; ++j) {
        hash = (hash ^ uint32_t(key[j])) * 0x9e3779b97f4a7c15ULL;
        hash ^= hash >> 32;
    }
    const size_t mask = slots.size() - 1;
    size_t slot = hash & mask;
    while (slots[slot] && !std::equal(key, key + n, data.data() + (slots[slot] - n))) {
        slot = (slot + 1) & mask;
    }
    return slot;
}

} // namespace

common_hyperword_corpus::common_hyperword_corpus(common_hyperword_corpus && other) noexcept {
    *this = std::move(other);
}

common_hyperword_corpus & common_hyperword_corpus::operator=(common_hyperword_corpus && other) noexcept {
    data    = std::exchange(other.data, {});
    docs    = std::exchange(other.docs, 0);
    triples = std::exchange(other.triples, {});
    quads   = std::exchange(other.quads, {});
    return *this;
}

void common_hyperword_corpus::clear() {
    *this = {};
}

void common_hyperword_corpus::add_document(const llama_tokens & tokens) {
    if (tokens.empty() || std::any_of(tokens.begin(), tokens.end(), [](llama_token t) { return t < 0; })) {
        return;
    }
    if (tokens.size() >= UINT32_MAX - data.size()) {
        throw std::length_error("hyperword corpus too large");
    }
    triples = {};
    quads = {};
    if (docs) {
        data.push_back(LLAMA_TOKEN_NULL);
    }
    data.insert(data.end(), tokens.begin(), tokens.end());
    ++docs;
}

void common_hyperword_corpus::build() {
    if (data.size() < 5) {
        return;
    }

    // Intern exact keys by their first end offset. A quad is both a triple's
    // extension and a context, but only occurrences with a successor vote.
    struct position {
        uint32_t triple, quad, quint;
        uint32_t after_triple, after_quad;
        uint32_t quads, quints;
    };
    std::vector<position> stats(data.size() + 1);
    size_t repeated3 = 0, distinct4 = 0;
    {
        const size_t cap = table_size(data.size());
        offsets keys3(cap), keys4(cap), keys5(cap);
        size_t run = 0;
        for (size_t i = 1; i <= data.size(); ++i) {
            run = data[i - 1] < 0 ? 0 : run + 1;
            auto intern = [&](offsets & slots, size_t n) {
                uint32_t & end = slots[find_slot(slots, data, data.data() + (i - n), n)];
                if (!end) {
                    end = uint32_t(i);
                }
                return end;
            };
            auto & cur = stats[i];
            const auto & prev = stats[i - 1];
            if (run >= 3) {
                cur.triple = intern(keys3, 3);
            }
            if (run >= 4) {
                cur.quad = intern(keys4, 4);
                ++stats[cur.quad].quads;
                if (++stats[prev.triple].after_triple == 2) {
                    ++repeated3;
                }
            }
            if (run >= 5) {
                cur.quint = intern(keys5, 5);
                ++stats[cur.quint].quints;
                if (++stats[prev.quad].after_quad == 1) {
                    ++distinct4;
                }
            }
        }
    }

    // Check each extension at its first occurrence. Both gates require a strict
    // majority, so at most one next token can qualify per context.
    index next3, next4;
    next3.slots.resize(table_size(repeated3));
    next4.slots.resize(table_size(distinct4));
    for (size_t i = 4; i <= data.size(); ++i) {
        const auto & cur = stats[i];
        const auto & prev = stats[i - 1];
        auto select = [&](index & table, size_t n) {
            const llama_token * key = data.data() + (i - 1 - n);
            uint32_t & pos = table.slots[find_slot(table.slots, data, key, n)];
            if (!pos) {
                pos = uint32_t(i - 1);
                ++table.used;
            }
        };
        if (cur.quint == i && 3ULL*cur.quints >= 2ULL*stats[prev.quad].after_quad) {
            select(next4, 4);
        }
        if (cur.quad == i && cur.quads >= 2 && 4ULL*cur.quads >= 3ULL*stats[prev.triple].after_triple) {
            select(next3, 3);
        }
    }
    triples = std::move(next3);
    quads   = std::move(next4);
}

namespace {

constexpr size_t cache_header_size = 80;
constexpr uint64_t max_cache_bytes = 128*1024*1024;
constexpr uint64_t max_cache_tokens = 8*1024*1024;

// Encode fields individually so the format is independent of host byte order and struct padding.
static void put_le(char * dst, uint64_t value, size_t width = 8) {
    for (size_t i = 0; i < width; ++i) {
        dst[i] = char(value & 0xff);
        value >>= 8;
    }
}

static uint64_t get_le(const char * src, size_t width = 8) {
    uint64_t value = 0;
    for (size_t i = 0; i < width; ++i) {
        value |= uint64_t(uint8_t(src[i])) << (8*i);
    }
    return value;
}

static uint64_t payload_checksum(std::string_view bytes) {
    uint64_t hash = 14695981039346656037ULL;
    for (unsigned char byte : bytes) {
        hash = (hash ^ byte) * 1099511628211ULL;
    }
    return hash;
}

static bool valid_table_size(uint64_t slots, uint64_t used) {
    return slots <= max_cache_bytes / 4 && (slots & (slots - 1)) == 0 && used <= slots / 2;
}

} // namespace

bool common_hyperword_corpus::save_to_file(const std::string & path, uint64_t vocab_hash) const try {
    if (path.empty() || data.size() > max_cache_tokens ||
            !valid_table_size(quads.slots.size(), quads.used) || !valid_table_size(triples.slots.size(), triples.used)) {
        return false;
    }
    const size_t bytes = cache_header_size + 4*(data.size() + quads.slots.size() + triples.slots.size());
    if (bytes > max_cache_bytes || (data.size() >= 5 && quads.slots.empty())) {
        return false;
    }

    std::string file(bytes, '\0');
    file.replace(0, 8, "LLHWIDX1");
    put_le(file.data() + 8, 1, 4); // version, followed by four reserved zero bytes
    put_le(file.data() + 16, vocab_hash);
    put_le(file.data() + 24, docs);
    put_le(file.data() + 32, data.size()); // includes document separators
    put_le(file.data() + 40, quads.slots.size());
    put_le(file.data() + 48, quads.used);
    put_le(file.data() + 56, triples.slots.size());
    put_le(file.data() + 64, triples.used);

    char * out = file.data() + cache_header_size;
    auto write = [&](const auto & values) {
        for (auto v : values) {
            put_le(out, uint32_t(v), 4);
            out += 4;
        }
    };
    write(data);
    write(quads.slots);
    write(triples.slots);
    put_le(file.data() + 72, payload_checksum(std::string_view(file).substr(cache_header_size)));
    fs_write_atomic(path, file);
    return true;
} catch (const std::exception &) {
    return false;
}

bool common_hyperword_corpus::load_from_file(const std::string & path, uint64_t vocab_hash) {
    return load_from_file(path, vocab_hash, UINT32_MAX);
}

bool common_hyperword_corpus::load_from_file(const std::string & path, uint64_t vocab_hash, uint32_t n_vocab) try {
    if (!std::filesystem::is_regular_file(path)) {
        return false;
    }
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    const std::streamoff bytes = in.tellg();
    char header[cache_header_size];
    if (bytes < std::streamoff(cache_header_size) || bytes > std::streamoff(max_cache_bytes) ||
            !in.seekg(0) || !in.read(header, sizeof(header)) ||
            std::string_view(header, 8) != "LLHWIDX1" || get_le(header + 8, 4) != 1 ||
            get_le(header + 12, 4) != 0 || get_le(header + 16) != vocab_hash) {
        return false;
    }
    const uint64_t n_docs   = get_le(header + 24);
    const uint64_t n_tokens = get_le(header + 32);
    const uint64_t slots4   = get_le(header + 40);
    const uint64_t used4    = get_le(header + 48);
    const uint64_t slots3   = get_le(header + 56);
    const uint64_t used3    = get_le(header + 64);
    if (n_tokens > max_cache_tokens || n_docs > n_tokens ||
            !valid_table_size(slots4, used4) || !valid_table_size(slots3, used3) ||
            cache_header_size + 4*(n_tokens + slots4 + slots3) != uint64_t(bytes)) {
        return false;
    }

    std::string payload(size_t(bytes) - cache_header_size, '\0');
    if (!in.read(payload.data(), payload.size()) || in.peek() != EOF ||
            payload_checksum(payload) != get_le(header + 72)) {
        return false;
    }

    common_hyperword_corpus loaded;
    const char * cursor = payload.data();
    auto read = [&]() {
        const uint32_t value = uint32_t(get_le(cursor, 4));
        cursor += 4;
        return value;
    };
    loaded.data.resize(n_tokens);
    bool boundary = true;
    for (auto & token : loaded.data) {
        const uint32_t value = read();
        if (value == uint32_t(LLAMA_TOKEN_NULL)) {
            if (boundary) {
                return false;
            }
            boundary = true;
            token = LLAMA_TOKEN_NULL;
        } else {
            if (value > INT32_MAX || value >= n_vocab) {
                return false;
            }
            loaded.docs += boundary;
            boundary = false;
            token = llama_token(value);
        }
    }
    if (loaded.docs != n_docs || (boundary && n_tokens)) {
        return false;
    }

    auto load_index = [&](index & table, size_t n, size_t slots, size_t used) {
        table.slots.resize(slots);
        for (uint32_t & pos : table.slots) {
            pos = read();
            if (!pos) {
                continue;
            }
            if (pos < n || pos >= n_tokens || loaded.data[pos] < 0 ||
                    std::any_of(loaded.data.begin() + (pos - n), loaded.data.begin() + pos,
                                [](llama_token t) { return t < 0; })) {
                return false;
            }
            ++table.used;
        }
        // A forged occupancy count could otherwise leave find_slot without an empty slot.
        return table.used == used;
    };
    if (!load_index(loaded.quads, 4, slots4, used4) || !load_index(loaded.triples, 3, slots3, used3)) {
        return false;
    }
    *this = std::move(loaded);
    return true;
} catch (const std::exception &) {
    return false;
}

void common_hyperword_corpus::draft(
        const llama_tokens & prompt, llama_token last, int32_t budget, llama_tokens & result) const {
    const size_t n = prompt.size();
    if (budget <= 0 || last < 0 || n < 2 || prompt[n - 2] < 0 || prompt[n - 1] < 0 || !result.empty()) {
        return;
    }
    llama_token key[] = { n >= 3 ? prompt[n - 3] : LLAMA_TOKEN_NULL, prompt[n - 2], prompt[n - 1], last };
    for (int32_t step = 0; step < budget; ++step) {
        uint32_t pos = 0;
        if (key[0] >= 0 && quads.used) {
            pos = quads.slots[find_slot(quads.slots, data, key, 4)];
        }
        if (!pos && triples.used) {
            pos = triples.slots[find_slot(triples.slots, data, key + 1, 3)];
        }
        if (!pos || data[pos] < 0) {
            break;
        }
        result.push_back(data[pos]);
        key[0] = key[1];
        key[1] = key[2];
        key[2] = key[3];
        key[3] = data[pos];
    }
}
