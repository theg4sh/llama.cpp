#include "common.h"
#include "hyperword.h"
#include "llama-cpp.h"
#include "sampling.h"
#include "speculative.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <map>
#include <random>
#include <utility>

static common_speculative_ptr make_drafter(int32_t limit) {
    common_params_speculative params;
    params.types       = common_speculative_types_from_names({"hyperword"});
    params.draft.n_max = limit;
    common_speculative_ptr spec(common_speculative_init(params, 1));
    GGML_ASSERT(spec && common_speculative_n_max(spec.get()) == common_speculative_n_max(&params));
    GGML_ASSERT(common_speculative_type_name_str(params.types) == "hyperword");
    return spec;
}

static llama_tokens propose(common_speculative * spec, const llama_tokens & prompt, llama_token last, int32_t limit = -1) {
    llama_tokens result;
    auto & dp = common_speculative_get_draft_params(spec, 0);
    dp.drafting = true;
    dp.n_max    = limit;
    dp.prompt   = &prompt;
    dp.id_last  = last;
    dp.result   = &result;
    common_speculative_draft(spec);
    GGML_ASSERT(!dp.drafting);
    dp = {};
    return result;
}

static void test_hyperword_limits() {
    const llama_tokens prompt(64, 42);
    common_params_speculative params;
    params.types = { COMMON_SPECULATIVE_TYPE_HYPERWORD };
    params.draft.n_max = 2;
    common_speculative_ptr inherited(common_speculative_init(params, 1));
    GGML_ASSERT(params.hyperword_n_max == -1 && params.hyperword_n_min == 1);
    GGML_ASSERT(common_speculative_n_max(&params) == 2 && common_speculative_n_max(inherited.get()) == 2);
    GGML_ASSERT(propose(inherited.get(), prompt, 42) == llama_tokens(2, 42));

    params.hyperword_n_max = 8;
    params.hyperword_n_min = 3;
    common_speculative_ptr spec(common_speculative_init(params, 1));
    GGML_ASSERT(common_speculative_n_max(spec.get()) == 8);
    GGML_ASSERT(propose(spec.get(), prompt, 42) == llama_tokens(8, 42));
    GGML_ASSERT(propose(spec.get(), prompt, 42, 3) == llama_tokens(3, 42));
    GGML_ASSERT(propose(spec.get(), prompt, 42, 2).empty());
    GGML_ASSERT(propose(spec.get(), llama_tokens(5, 42), 42).empty());

    for (auto type : { COMMON_SPECULATIVE_TYPE_DRAFT_MTP, COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH }) {
        params.types = { COMMON_SPECULATIVE_TYPE_HYPERWORD, type };
        params.hyperword_n_max = 8;
        GGML_ASSERT(common_speculative_n_max(&params) == 8);
        params.hyperword_n_max = 0;
        GGML_ASSERT(common_speculative_n_max(&params) == 2);
    }
}

static void test_packing() {
    common_hyperword_prompt saved;
    std::mt19937 rng(173);
    for (int size : {0, 1, 2, 3, 511, 512, 513, 1024, 4097, 65537}) {
        for (int alphabet : {1, 2, 7, 64, 4096}) {
            llama_tokens tokens(size);
            for (auto & t : tokens) {
                t = rng() % alphabet;
            }
            saved.assign(tokens, true);
            GGML_ASSERT(saved.size() == tokens.size() && saved.words() <= tokens.size());
            if (size >= 511 && alphabet == 1) {
                GGML_ASSERT(saved.words() < tokens.size() / 4);
            }
            GGML_ASSERT(saved.expand() == tokens);
            GGML_ASSERT(saved.expand() == tokens);
            saved.assign(tokens, false);
            GGML_ASSERT(saved.words() == tokens.size() && saved.expand() == tokens);
        }
    }

    llama_tokens invalid(1024, 42);
    invalid.back() = LLAMA_TOKEN_NULL;
    saved.assign(invalid, true);
    GGML_ASSERT(saved.words() == invalid.size() && saved.expand() == invalid);
    saved.assign({INT32_MAX, 0, INT32_MAX, 0, INT32_MAX, 0}, true);
    GGML_ASSERT(saved.words() < saved.size());
    GGML_ASSERT(saved.expand() == llama_tokens({INT32_MAX, 0, INT32_MAX, 0, INT32_MAX, 0}));
    saved.clear();
    GGML_ASSERT(saved.size() == 0 && saved.expand().empty());
}

static void print_list(const llama_tokens & tokens) {
    printf("[");
    for (size_t i = 0; i < tokens.size(); ++i) {
        printf("%s%d", i ? ";" : "", tokens[i]);
    }
    printf("]");
}

// Emit checkable equations instead of trusting a second C++ implementation.
static void test_prompts(common_speculative * spec, bool coq) {
    if (coq) {
        printf("From Coq Require Import List. Import ListNotations. Require Import Hyperword.\n");
    }
    int cases = 0;
    int hits  = 0;
    for (int n = 1; n <= 9; ++n) {
        for (int bits = 0; bits < (1 << n); ++bits) {
            llama_tokens prompt;
            for (int i = 0; i < n; ++i) {
                prompt.push_back((bits >> i) & 1);
            }
            common_hyperword_prompt saved;
            saved.assign(prompt, true);
            GGML_ASSERT(saved.expand() == prompt);
            for (llama_token last : {0, 1}) {
                const auto result = propose(spec, prompt, last);
                if (!result.empty()) {
                    llama_tokens witness = {prompt.back(), last};
                    witness.insert(witness.end(), result.begin(), result.end());
                    GGML_ASSERT(std::search(prompt.begin(), prompt.end(), witness.begin(), witness.end()) != prompt.end());
                    ++hits;
                }
                if (coq) {
                    printf("Example run%d : draft [%d;%d] ", cases, last, prompt.back());
                    print_list(prompt);
                    printf(" 8 = ");
                    print_list(result);
                    printf(". Proof. vm_compute. reflexivity. Qed.\n");
                }
                ++cases;
            }
        }
    }
    GGML_ASSERT(hits > 0 && hits < cases);
    if (coq) {
        // Exercise clipped and nested joins beyond the exhaustive small domain.
        for (int limit : {0, 1, 3, 8}) {
            const llama_tokens repeated(32, 2);
            printf("Example clip%d : draft [2;2] ", limit);
            print_list(repeated);
            printf(" %d = ", limit);
            print_list(propose(spec, repeated, 2, limit));
            printf(". Proof. vm_compute. reflexivity. Qed.\n");
        }
    }
    fprintf(stderr, "%d drafts over %d binary cases\n", hits, cases);
}

static void test_corpus() {
    common_hyperword_corpus corpus;
    auto draft = [&](const llama_tokens & prompt, llama_token last, int32_t budget = 8) {
        llama_tokens result;
        result.reserve(512);
        corpus.draft(prompt, last, budget, result);
        return result;
    };

    corpus.build();
    GGML_ASSERT(corpus.empty() && draft({1, 2}, 3).empty());
    corpus.add_document({});
    corpus.add_document({1, 2, LLAMA_TOKEN_NULL, 3, 4});
    GGML_ASSERT(corpus.empty());
    corpus.add_document({1, 2});
    corpus.add_document({3, 4, 5});
    corpus.build();
    GGML_ASSERT(corpus.entries3() == 0 && corpus.entries4() == 0);
    GGML_ASSERT(draft({1, 2, 3}, 4).empty());

    corpus.clear();
    corpus.add_document({1, 2, 3, 4, 5, 6, 7});
    corpus.add_document({8, 9, 10, 11});
    corpus.build();
    GGML_ASSERT(corpus.size() == 11 && corpus.documents() == 2);
    GGML_ASSERT(corpus.entries4() == 3 && corpus.entries3() == 0);
    GGML_ASSERT(draft({2, 3}, 4).empty()); // singleton triple
    GGML_ASSERT(draft({0, 1, 2, 3}, 4) == llama_tokens({5, 6, 7}));
    GGML_ASSERT(draft({1, 2, 3}, 4, 2) == llama_tokens({5, 6}));
    GGML_ASSERT(draft({1, 2, 3}, 4, 0).empty() && draft({1, 2, 3}, 4, -1).empty());
    GGML_ASSERT(draft({3, 4, 5}, 6, INT32_MAX) == llama_tokens{7});
    GGML_ASSERT(draft({4, 5, 6}, 7).empty() && draft({5, 6, 7}, 8).empty());
    GGML_ASSERT(draft({}, 3).empty() && draft({2}, 3).empty());
    GGML_ASSERT(draft({1, 2, -1}, 4).empty() && draft({1, -1, 3}, 4).empty() && draft({1, 2, 3}, -1).empty());

    // Both contexts become ambiguous at the third prediction.
    corpus.clear();
    corpus.add_document({1, 2, 3, 4, 5, 6, 7, 8});
    corpus.add_document({9, 2, 3, 4, 5, 6, 8, 7});
    corpus.build();
    GGML_ASSERT(draft({1, 2, 3}, 4) == llama_tokens({5, 6}));
    GGML_ASSERT(draft({2, 3}, 4) == llama_tokens({5, 6})); // start with a repeated triple
    GGML_ASSERT(draft({3, 4, 5}, 6).empty());
    GGML_ASSERT(draft({3}, 4).empty()); // even a deterministic pair is insufficient

    corpus.clear();
    corpus.add_document({1, 2, 3, 4, 5});
    corpus.add_document({1, 2, 3, 4, 6});
    corpus.build();
    GGML_ASSERT(draft({1, 2, 3}, 4).empty());
    corpus.add_document({1, 2, 3, 4, 5});
    corpus.build();
    GGML_ASSERT(draft({1, 2, 3}, 4) == llama_tokens{5}); // 2/3 qualifies only for the quad
    GGML_ASSERT(draft({2, 3}, 4).empty());
    corpus.add_document({7, 2, 3, 4, 5});
    corpus.build();
    GGML_ASSERT(draft({9, 2, 3}, 4) == llama_tokens{5}); // exactly 3/4
    corpus.add_document({8, 2, 3, 4, 6});
    for (int i = 0; i < 3; ++i) {
        corpus.add_document({7, 2, 3, 4, 5});
    }
    corpus.build();
    GGML_ASSERT(draft({2, 3}, 4) == llama_tokens{5});
    GGML_ASSERT(draft({8, 2, 3}, 4) == llama_tokens{6}); // quad overrides triple
    GGML_ASSERT(draft({10, 11, 12}, 13).empty());

    common_hyperword_corpus moved(std::move(corpus));
    GGML_ASSERT(corpus.empty() && corpus.size() == 0 && corpus.documents() == 0);
    GGML_ASSERT(corpus.entries3() == 0 && corpus.entries4() == 0 && draft({8, 2, 3}, 4).empty());
    corpus = std::move(moved);
    GGML_ASSERT(moved.empty() && !moved.entries3() && !moved.entries4());
    GGML_ASSERT(draft({8, 2, 3}, 4) == llama_tokens{6});

    // A common pair with a deterministic successor and singleton triples is still noise.
    corpus.clear();
    for (int i = 10; i < 110; ++i) {
        corpus.add_document({i, 1, 2, 3});
    }
    corpus.build();
    for (int i = 10; i < 110; ++i) {
        GGML_ASSERT(draft({999, i, 1}, 2).empty());
    }

    corpus.clear();
    corpus.add_document(llama_tokens(6, 0));
    corpus.build();
    GGML_ASSERT(draft({0, 0, 0}, 0, 512) == llama_tokens(512, 0));

    corpus.clear();
    llama_tokens large(50000);
    for (size_t i = 0; i < large.size(); ++i) {
        large[i] = INT32_MAX - int32_t(i);
    }
    corpus.add_document(large);
    corpus.build();
    GGML_ASSERT(corpus.entries4() == large.size() - 4 && corpus.entries3() == 0);
    for (size_t i = 4; i < large.size(); i += 97) {
        GGML_ASSERT(draft({large[i-4], large[i-3], large[i-2]}, large[i-1], 1) == llama_tokens{large[i]});
    }
    GGML_ASSERT(draft({large[0], large[1], large[2]}, large[3], 512) == llama_tokens(large.begin() + 4, large.begin() + 516));
}

// Independent reference: count successors directly in each document, without hashing or sentinels.
static llama_tokens reference_draft(const std::vector<llama_tokens> & docs, llama_tokens history, int budget) {
    const size_t start = history.size();
    for (int step = 0; step < budget; ++step) {
        llama_token next = LLAMA_TOKEN_NULL;
        for (size_t n : {4, 3}) {
            if (history.size() < n) {
                continue;
            }
            std::map<llama_token, int> counts;
            int total = 0, best = 0;
            llama_token candidate = LLAMA_TOKEN_NULL;
            for (const auto & doc : docs) {
                for (size_t i = n; i < doc.size(); ++i) {
                    if (std::equal(history.end() - n, history.end(), doc.begin() + (i - n))) {
                        ++total;
                        if (++counts[doc[i]] > best) {
                            best = counts[doc[i]];
                            candidate = doc[i];
                        }
                    }
                }
            }
            if (total && (n == 4 ? 3*best >= 2*total : best >= 2 && 4*best >= 3*total)) {
                next = candidate;
                break;
            }
        }
        if (next < 0) {
            break;
        }
        history.push_back(next);
    }
    return llama_tokens(history.begin() + start, history.end());
}

static void test_corpus_random() {
    std::mt19937 rng(173);
    for (int trial = 0; trial < 100; ++trial) {
        common_hyperword_corpus corpus;
        std::vector<llama_tokens> docs(1 + rng()%8);
        const int alphabet = 2 + rng()%5;
        for (auto & doc : docs) {
            doc.resize(rng()%24);
            for (auto & t : doc) {
                t = rng()%alphabet;
            }
            corpus.add_document(doc);
        }
        corpus.build();
        for (int q = 0; q < 100; ++q) {
            llama_tokens prompt(1 + rng()%5);
            for (auto & t : prompt) {
                t = rng()%alphabet;
            }
            const auto last = llama_token(rng()%alphabet);
            const int budget = rng()%17;
            llama_tokens result;
            result.reserve(budget);
            corpus.draft(prompt, last, budget, result);
            prompt.push_back(last);
            GGML_ASSERT(result == reference_draft(docs, prompt, budget));
        }
    }
}

static void test_cache() {
    namespace fs = std::filesystem;
    const auto dir = fs::temp_directory_path() / ("test-hyperword-cache-" + std::to_string(std::random_device{}()));
    GGML_ASSERT(fs::create_directory(dir));
    const auto path = (dir / "index.bin").string();
    constexpr uint64_t hash = 0x0123456789abcdefULL;
    common_hyperword_corpus corpus, loaded;
    GGML_ASSERT(corpus.save_to_file(path, hash));
    GGML_ASSERT(loaded.load_from_file(path, hash) && loaded.empty());

    for (int i = 0; i < 32; ++i) {
        corpus.add_document({i, 40, 41, 42, 43, 44, i, 45});
    }
    corpus.build();
    GGML_ASSERT(corpus.save_to_file(path, hash));
    GGML_ASSERT(loaded.load_from_file(path, hash));
    GGML_ASSERT(loaded.size() == corpus.size() && loaded.documents() == corpus.documents());
    GGML_ASSERT(loaded.entries3() == corpus.entries3() && loaded.entries4() == corpus.entries4());
    GGML_ASSERT(loaded.entries3() && loaded.entries4());

    std::mt19937 rng(173);
    int hits = 0;
    for (int i = 0; i < 1000; ++i) {
        const llama_token id = rng()%32;
        const llama_tokens doc = {id, 40, 41, 42, 43, 44, id, 45};
        const size_t end = 2 + rng()%6;
        const size_t width = std::min<size_t>(end, 2 + rng()%3);
        llama_tokens prompt(doc.begin() + (end - width), doc.begin() + end);
        const int budget = rng()%9;
        llama_tokens expected, actual;
        corpus.draft(prompt, doc[end], budget, expected);
        loaded.draft(prompt, doc[end], budget, actual);
        GGML_ASSERT(actual == expected);
        hits += !actual.empty();
    }
    GGML_ASSERT(hits > 0 && hits < 1000);
    GGML_ASSERT(!loaded.load_from_file(path, hash + 1));
    GGML_ASSERT(!loaded.load_from_file(path, hash, 45)); // id 45 is outside this vocabulary
    GGML_ASSERT(!corpus.save_to_file(dir.string(), hash));

    std::ifstream in(path, std::ios::binary);
    const std::string good((std::istreambuf_iterator<char>(in)), {});
    in.close();
    constexpr size_t header = 80;
    GGML_ASSERT(good.size() > header && good.compare(0, 8, "LLHWIDX1") == 0);
    auto put = [](std::string & bytes, size_t offset, uint64_t value, size_t n = 8) {
        for (size_t j = 0; j < n; ++j) {
            bytes.at(offset + j) = char(value >> (8*j));
        }
    };
    auto reject = [&](std::string bytes, bool repair_checksum = false) {
        if (repair_checksum) {
            uint64_t checksum = 14695981039346656037ULL;
            for (size_t j = header; j < bytes.size(); ++j) {
                checksum = (checksum ^ uint8_t(bytes[j])) * 1099511628211ULL;
            }
            put(bytes, 72, checksum);
        }
        fs_write_atomic(path, bytes);
        GGML_ASSERT(!loaded.load_from_file(path, hash));
        llama_tokens result;
        loaded.draft({1, 40, 41}, 42, 8, result);
        GGML_ASSERT(result == llama_tokens({43, 44})); // failed loads leave the previous corpus intact
    };
    reject(good.substr(0, header - 1));
    reject(good.substr(0, good.size() - 1));
    reject(good + "x");
    for (size_t offset : {size_t(0), size_t(8), size_t(12), size_t(24), size_t(48), header}) {
        auto bad = good;
        bad[offset] ^= 1;
        reject(bad);
    }
    for (size_t offset : {32, 40, 48, 56, 64}) {
        auto bad = good;
        put(bad, offset, UINT64_MAX);
        reject(bad);
    }

    const size_t n_tokens = corpus.size() + corpus.documents() - 1;
    const size_t quads = header + 4*n_tokens;
    size_t slot = quads;
    while (good.compare(slot, 4, "\0\0\0\0", 4) == 0) {
        slot += 4;
    }
    for (uint32_t pos : {1u, uint32_t(n_tokens), 8u, 9u}) { // underflow, overflow, separator, key across separator
        auto bad = good;
        put(bad, slot, pos, 4);
        reject(bad, true);
    }
    auto bad = good;
    put(bad, header + 4*4, uint32_t(-2), 4); // negative successor of [0,40,41,42]
    reject(bad, true);
    bad = good;
    put(bad, 40, uint8_t(good[40]) + 1); // non-power-of-two slot count with matching file length
    bad.insert(quads, 4, '\0');
    reject(bad, true);
    fs::remove_all(dir);
}

static void test_warmup(llama_context * ctx) {
    namespace fs = std::filesystem;
    const auto dir = fs::temp_directory_path() / ("test-hyperword-" + std::to_string(std::random_device{}()));
    GGML_ASSERT(fs::create_directory(dir));
    GGML_ASSERT(fs::create_directory(dir / "src"));
    GGML_ASSERT(fs::create_directory(dir / "build"));
    // The test vocabulary hashes five bytes per token. First four tokens are identical.
    const std::string source = "aaaaaaaaaaaaaaaaaaaabbbbbcccccddddd";
    const auto tokens = common_tokenize(ctx, source, false, false);
    GGML_ASSERT(tokens.size() == 7 && tokens[0] != tokens[4]);
    const auto file = dir / "src" / "example.cpp";
    std::ofstream(file) << source;
    std::ofstream(dir / "build" / "ignored.cpp") << std::string(100, 'a');
    std::ofstream(dir / "binary", std::ios::binary) << std::string(100, 'a') << '\0';

    common_params_speculative params;
    params.types = { COMMON_SPECULATIVE_TYPE_HYPERWORD };
    params.draft.ctx_tgt = ctx;
    params.draft.n_max = 64;
    const llama_token a = tokens[0];
    const auto before = llama_memory_seq_pos_max(llama_get_memory(ctx), 0);
    for (const auto & path : {file, dir}) {
        params.hyperword_corpus = path.string();
        common_speculative_ptr warm(common_speculative_init(params, 1));
        GGML_ASSERT(warm && common_speculative_n_max(warm.get()) == 64);
        GGML_ASSERT(propose(warm.get(), {a, a, a}, a) == llama_tokens(tokens.begin() + 4, tokens.end()));
        GGML_ASSERT(propose(warm.get(), {a, a, a}, a, 1) == llama_tokens{tokens[4]});
        GGML_ASSERT(propose(warm.get(), {a, a, a}, a, 0).empty());
        GGML_ASSERT(propose(warm.get(), {a, a, a}, INT32_MAX).empty());
        GGML_ASSERT(propose(warm.get(), llama_tokens(32, a), a, 4) == llama_tokens(4, a));
        GGML_ASSERT(llama_memory_seq_pos_max(llama_get_memory(ctx), 0) == before);
    }
    params.hyperword_cache = (dir / ".index").string();
    params.hyperword_corpus = file.string();
    common_speculative_ptr built(common_speculative_init(params, 1));
    GGML_ASSERT(built && fs::is_regular_file(params.hyperword_cache));
    const auto expected = propose(built.get(), {a, a, a}, a);
    GGML_ASSERT(expected == llama_tokens(tokens.begin() + 4, tokens.end()));
    params.hyperword_corpus.clear();
    common_speculative_ptr cached(common_speculative_init(params, 1));
    GGML_ASSERT(cached && propose(cached.get(), {a, a, a}, a) == expected);
    GGML_ASSERT(llama_memory_seq_pos_max(llama_get_memory(ctx), 0) == before);

    params.hyperword_corpus = file.string();
    fs_write_atomic(params.hyperword_cache, "truncated");
    common_speculative_ptr rebuilt(common_speculative_init(params, 1));
    GGML_ASSERT(rebuilt && propose(rebuilt.get(), {a, a, a}, a) == expected);
    GGML_ASSERT(fs::file_size(params.hyperword_cache) > 80);
    params.hyperword_cache.clear();

    params.hyperword_n_min = 3;
    common_speculative_ptr gated(common_speculative_init(params, 1));
    GGML_ASSERT(propose(gated.get(), {a, a, a}, a, 2).empty());
    GGML_ASSERT(propose(gated.get(), {a, a, a}, a, 3) == llama_tokens(tokens.begin() + 4, tokens.end()));
    params.hyperword_n_min = 1;

    // Oversized text contributes its prefix. Binary files consume the separate scan budget.
    std::ofstream(file, std::ios::binary) << source << std::string(5*1024*1024, 'x');
    params.hyperword_corpus = file.string();
    common_speculative_ptr prefix(common_speculative_init(params, 1));
    GGML_ASSERT(propose(prefix.get(), {a, a, a}, a, 1) == llama_tokens{tokens[4]});
    for (int i = 0; i < 4; ++i) {
        std::ofstream binary(dir / std::to_string(i), std::ios::binary);
        binary.seekp(4*1024*1024 - 1);
        binary.put('\0');
        GGML_ASSERT(binary.good());
    }
    params.hyperword_corpus = dir.string();
    common_speculative_ptr limited(common_speculative_init(params, 1));
    GGML_ASSERT(limited && propose(limited.get(), {a, a, a}, a).empty());
    GGML_ASSERT(propose(limited.get(), llama_tokens(32, a), a, 4) == llama_tokens(4, a));
    fs::remove_all(dir);
}

static void test_target(common_speculative * spec, const char * path) {
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model_ptr model(llama_model_load_from_file(path, mp));
    GGML_ASSERT(model);
    auto cp = llama_context_default_params();
    cp.n_ctx = 128;
    llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
    GGML_ASSERT(ctx);
    test_warmup(ctx.get());

    // Force full, partial and zero matches on the tiny random fixture.
    common_hyperword_prompt saved;
    saved.assign(llama_tokens(32, 42), true);
    GGML_ASSERT(saved.words() < saved.size());
    const auto & prompt = saved.expand();
    const auto word = propose(spec, prompt, 42);
    GGML_ASSERT(word.size() >= 4 && word == llama_tokens(word.size(), 42));
    for (size_t accept : {word.size(), size_t(1), size_t(0)}) {
        llama_memory_clear(llama_get_memory(ctx.get()), true);
        auto draft = word;
        if (accept < draft.size()) {
            draft[accept] = 43;
        }
        common_batch batch(ctx.get());
        for (llama_token t : prompt) {
            batch.add(t, batch.size(), 0, false);
        }
        std::vector<int> idxs;
        idxs.push_back(batch.add(42, batch.size(), 0, true));
        for (llama_token t : draft) {
            idxs.push_back(batch.add(t, batch.size(), 0, true));
        }
        GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);

        common_params_sampling params;
        params.temp = 0;
        params.logit_bias = {{42, 10000.0f}};
        common_sampler_ptr sampler(common_sampler_init(model.get(), params));
        const auto actual = common_sampler_sample_and_accept_n(sampler.get(), ctx.get(), idxs, draft);
        GGML_ASSERT(actual == llama_tokens(accept + 1, 42));
        common_speculative_accept(spec, 0, static_cast<uint16_t>(actual.size() - 1));
    }

    // Exercise real neural fallback with the CPU fixture. Five repeated tokens yield a two-token live match.
    llama_context_ptr dft(llama_init_from_model(model.get(), cp));
    GGML_ASSERT(dft);
    common_params_speculative params;
    params.types = { COMMON_SPECULATIVE_TYPE_HYPERWORD, COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE };
    params.draft.ctx_tgt = ctx.get();
    params.draft.ctx_dft = dft.get();
    params.draft.p_min = 0.0f;
    params.hyperword_n_max = 8;
    params.hyperword_n_min = 3;
    for (int limit : {0, 2}) {
        params.draft.n_max = limit;
        common_speculative_ptr chain(common_speculative_init(params, 1));
        GGML_ASSERT(common_speculative_n_max(chain.get()) == 8);
        GGML_ASSERT(propose(chain.get(), llama_tokens(64, 42), 42) == llama_tokens(8, 42));
        GGML_ASSERT(propose(chain.get(), llama_tokens(5, 42), 42, 8).size() == (size_t) limit);
    }
}

int main(int argc, char ** argv) {
    GGML_ASSERT(argc == 2);
    auto spec = make_drafter(8);
    const bool coq = strcmp(argv[1], "--coq") == 0;
    test_hyperword_limits();
    test_packing();
    test_corpus();
    test_corpus_random();
    test_cache();
    test_prompts(spec.get(), coq);
    if (coq) {
        return 0;
    }

    const llama_tokens repeated(32, 0);
    GGML_ASSERT(propose(spec.get(), repeated, 0, 1) == llama_tokens{0});
    GGML_ASSERT(propose(spec.get(), repeated, 0, 0).empty());
    GGML_ASSERT(propose(spec.get(), repeated, LLAMA_TOKEN_NULL).empty());
    GGML_ASSERT(propose(spec.get(), {0, 0, 0, 0, LLAMA_TOKEN_NULL, 0}, 0).empty());
    GGML_ASSERT(propose(spec.get(), {}, 0).empty());
    GGML_ASSERT(propose(spec.get(), {0, 1, 2, 3}, 4).empty());
    GGML_ASSERT(propose(make_drafter(0).get(), repeated, 0).empty());
    GGML_ASSERT(common_speculative_n_max(make_drafter(10000).get()) == 512);
    llama_tokens shifted = repeated;
    shifted.insert(shifted.end(), 512, 7);
    GGML_ASSERT(propose(spec.get(), shifted, 7) == llama_tokens(8, 7));

    llama_backend_init();
    test_target(spec.get(), argv[1]);
    llama_backend_free();
    return 0;
}
