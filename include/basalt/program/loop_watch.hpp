#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <string_view>
#include <vector>

namespace basalt::program {

struct LoopWatch {
    static constexpr int kMaxPeriod = 8;
    static constexpr int kTokens = 128;
    static constexpr int kRepeats = 32;
    static constexpr int kTokensAgain = 24;
    static constexpr int kRepeatsAgain = 6;
    static constexpr int kPromptFactor = 16;
    static constexpr int kCalmTokens = 512;
    static constexpr int kMaxBreaks = 6;
    static constexpr int kWindow = 96;
    static constexpr int kFewTokens = 16;
    static constexpr float kPenalty = -30.0f;
    static constexpr float kEndBoost = 100.0f;

    bool on = false;
    bool thinking = false;
    int32_t think_open = -1;
    int32_t think_close = -1;
    int breaks = 0;
    int last_break = 0;
    int first_break = 0;
    int count = 0;
    std::array<int32_t, kWindow> last{};
    std::array<int, kMaxPeriod + 1> run{};
    std::shared_ptr<const std::vector<int32_t>> prompt;
    std::shared_ptr<const std::vector<int32_t>> ends;

    void begin(const int64_t* ids, size_t n) {
        *this = LoopWatch{};
        on = true;
        auto seen = std::make_shared<std::vector<int32_t>>();
        seen->reserve(n);
        for (size_t i = 0; ids != nullptr && i < n; ++i) seen->push_back((int32_t) ids[i]);
        std::sort(seen->begin(), seen->end());
        seen->erase(std::unique(seen->begin(), seen->end()), seen->end());
        prompt = std::move(seen);
    }

    void set_reply(const int64_t* reply, size_t n, int32_t open, int32_t close, const std::vector<int64_t>& eos) {
        think_open = open;
        think_close = close;
        thinking = false;
        for (size_t i = 0; i < n; ++i) track_thinking((int32_t) reply[i]);
        ends = std::make_shared<const std::vector<int32_t>>(eos.begin(), eos.end());
    }

    void track_thinking(int32_t tok) {
        if (tok < 0) return;
        if (tok == think_open) thinking = true;
        else if (tok == think_close) { thinking = false; breaks = 0; }
    }

    bool recent_break() const { return breaks > 0 && count - last_break <= kCalmTokens; }

    int32_t back(int p) const { return last[(size_t) ((count - p) % kWindow)]; }

    bool stuck() const {
        if (!recent_break() || count - first_break < kWindow) return false;
        std::array<int32_t, kWindow> seen = last;
        std::sort(seen.begin(), seen.end());
        return std::unique(seen.begin(), seen.end()) - seen.begin() <= kFewTokens;
    }

    bool must_end() const { return recent_break() && (breaks + 1 >= kMaxBreaks || stuck()); }

    bool ends_block(int32_t tok) const {
        if (tok >= 0 && tok == think_close) return true;
        return ends != nullptr && std::find(ends->begin(), ends->end(), tok) != ends->end();
    }

    static bool has_digit(std::string_view s) {
        return std::any_of(s.begin(), s.end(), [](char c) { return c >= '0' && c <= '9'; });
    }

    static bool has_word(std::string_view s) {
        return std::any_of(s.begin(), s.end(), [](char c) {
            const auto u = (unsigned char) c;
            return u >= 0x80 || (u >= '0' && u <= '9') || (u >= 'a' && u <= 'z') || (u >= 'A' && u <= 'Z');
        });
    }

    template <typename Vocab>
    bool asked_for(const Vocab* sv, int p) const {
        for (int k = 1; k <= p; ++k) {
            const int32_t t = back(k);
            const std::string_view s = sv->token_bytes(t);
            if (has_digit(s) || (std::binary_search(prompt->begin(), prompt->end(), t) && has_word(s))) return true;
        }
        return false;
    }

    template <typename Vocab>
    int period(const Vocab* sv) const {
        if (!on) return 0;
        const bool again = recent_break();
        for (int p = 1; p <= kMaxPeriod; ++p) {
            const int limit = again ? std::max(kTokensAgain, p * kRepeatsAgain) : std::max(kTokens, p * kRepeats);
            if (run[(size_t) p] < limit) continue;
            if (run[(size_t) p] >= limit * kPromptFactor || !asked_for(sv, p)) return p;
        }
        return 0;
    }

    template <typename Vocab>
    bool active(const Vocab* sv) const { return on && (period(sv) != 0 || stuck()); }

    template <typename Vocab>
    bool hit(const Vocab* sv, int32_t tok) const {
        const int p = period(sv);
        if (p != 0 && tok == back(p)) return true;
        return on && stuck() && !ends_block(tok);
    }

    template <typename Vocab>
    void push(const Vocab* sv, int32_t tok) {
        if (!on) return;
        const int looping = period(sv);
        if (looping != 0 && tok != back(looping)) {
            if (!recent_break()) { breaks = 0; first_break = count; }
            ++breaks;
            last_break = count;
        }
        for (int p = 1; p <= kMaxPeriod; ++p)
            run[(size_t) p] = count >= p && back(p) == tok ? run[(size_t) p] + 1 : 0;
        last[(size_t) (count % kWindow)] = tok;
        ++count;
        track_thinking(tok);
    }

    void penalize(int p, size_t n_vocab, std::vector<float>& out) const {
        if (out.size() < n_vocab) out.resize(n_vocab, 0.0f);
        for (int k = 1; k <= p; ++k) {
            const int32_t t = back(k);
            if (t >= 0 && (size_t) t < out.size()) out[(size_t) t] += kPenalty;
        }
        if (!must_end()) return;
        auto boost = [&](int32_t t) { if (t >= 0 && (size_t) t < out.size()) out[(size_t) t] += kEndBoost; };
        if (thinking) boost(think_close);
        else if (ends != nullptr) for (const int32_t t : *ends) if (t != think_close) boost(t);
    }
};

}
