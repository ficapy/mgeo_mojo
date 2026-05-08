#include "mgeo_tokenizer.hpp"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace mgeo {

namespace {

std::string json_escape(const std::string& text) {
    std::ostringstream oss;
    for (unsigned char ch : text) {
        switch (ch) {
            case '\\':
                oss << "\\\\";
                break;
            case '"':
                oss << "\\\"";
                break;
            case '\b':
                oss << "\\b";
                break;
            case '\f':
                oss << "\\f";
                break;
            case '\n':
                oss << "\\n";
                break;
            case '\r':
                oss << "\\r";
                break;
            case '\t':
                oss << "\\t";
                break;
            default:
                if (ch < 0x20) {
                    oss << "\\u";
                    const char* hex = "0123456789abcdef";
                    oss << "00" << hex[(ch >> 4) & 0x0F] << hex[ch & 0x0F];
                } else {
                    oss << static_cast<char>(ch);
                }
        }
    }
    return oss.str();
}

int utf8_char_len_raw(unsigned char c) {
    if ((c & 0x80) == 0) {
        return 1;
    }
    if ((c & 0xE0) == 0xC0) {
        return 2;
    }
    if ((c & 0xF0) == 0xE0) {
        return 3;
    }
    if ((c & 0xF8) == 0xF0) {
        return 4;
    }
    return 1;
}

size_t char_to_byte_offset(const std::string& text, int char_index) {
    if (char_index <= 0) {
        return 0;
    }
    size_t byte_index = 0;
    int current_char = 0;
    while (byte_index < text.size() && current_char < char_index) {
        byte_index += static_cast<size_t>(
            utf8_char_len_raw(static_cast<unsigned char>(text[byte_index])));
        ++current_char;
    }
    return byte_index;
}

std::string utf8_substr_by_char_range(const std::string& text, int start, int end) {
    const size_t byte_start = char_to_byte_offset(text, start);
    const size_t byte_end = char_to_byte_offset(text, end);
    return text.substr(byte_start, byte_end - byte_start);
}

}  // namespace

BertWordPieceTokenizer::BertWordPieceTokenizer(
    const std::string& vocab_path,
    int max_length)
    : max_length_(max_length) {
    std::ifstream in(vocab_path);
    if (!in) {
        throw std::runtime_error("unable to open vocab file: " + vocab_path);
    }

    std::string line;
    int64_t index = 0;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (vocab_.find(line) != vocab_.end()) {
            continue;
        }
        vocab_.emplace(line, index++);
    }

    const auto get_token_id = [&](const std::string& token) -> int64_t {
        const auto it = vocab_.find(token);
        if (it == vocab_.end()) {
            throw std::runtime_error("vocab is missing required token: " + token);
        }
        return it->second;
    };

    cls_id_ = get_token_id("[CLS]");
    sep_id_ = get_token_id("[SEP]");
    pad_id_ = get_token_id("[PAD]");
    unk_id_ = get_token_id("[UNK]");
}

int BertWordPieceTokenizer::utf8_char_len(unsigned char c) {
    if ((c & 0x80) == 0) {
        return 1;
    }
    if ((c & 0xE0) == 0xC0) {
        return 2;
    }
    if ((c & 0xF0) == 0xE0) {
        return 3;
    }
    if ((c & 0xF8) == 0xF0) {
        return 4;
    }
    return 1;
}

std::vector<BertWordPieceTokenizer::BasicToken> BertWordPieceTokenizer::basic_tokenize(
    const std::string& text) const {
    std::vector<BasicToken> tokens;
    size_t i = 0;
    int char_pos = 0;

    while (i < text.size()) {
        const unsigned char c = static_cast<unsigned char>(text[i]);

        if ((c & 0x80) != 0) {
            const int len = utf8_char_len(c);
            if (i + static_cast<size_t>(len) > text.size()) {
                break;
            }
            tokens.push_back(BasicToken{text.substr(i, len), char_pos, char_pos + 1, false});
            i += static_cast<size_t>(len);
            ++char_pos;
            continue;
        }

        if (std::isalnum(c)) {
            const int start = char_pos;
            std::string token;
            while (i < text.size()) {
                const unsigned char current = static_cast<unsigned char>(text[i]);
                if ((current & 0x80) != 0 || !std::isalnum(current)) {
                    break;
                }
                token.push_back(static_cast<char>(std::tolower(current)));
                ++i;
                ++char_pos;
            }
            tokens.push_back(BasicToken{token, start, char_pos, true});
            continue;
        }

        if (std::isspace(c)) {
            ++i;
            ++char_pos;
            continue;
        }

        tokens.push_back(BasicToken{std::string(1, static_cast<char>(c)), char_pos, char_pos + 1, false});
        ++i;
        ++char_pos;
    }

    return tokens;
}

std::vector<BertWordPieceTokenizer::Piece> BertWordPieceTokenizer::word_piece(
    const BasicToken& token) const {
    const auto direct = vocab_.find(token.text);
    if (direct != vocab_.end()) {
        return {{direct->second, token.start, token.end}};
    }

    if (!token.ascii_word) {
        return {{unk_id_, token.start, token.end}};
    }

    std::vector<Piece> pieces;
    std::string current = token.text;
    bool is_first_piece = true;
    int current_start = token.start;

    while (!current.empty()) {
        int64_t match_id = -1;
        size_t match_len = 0;
        std::string candidate;

        for (size_t len = current.size(); len > 0; --len) {
            candidate.clear();
            if (!is_first_piece) {
                candidate.append("##");
            }
            candidate.append(current.data(), len);
            const auto it = vocab_.find(candidate);
            if (it != vocab_.end()) {
                match_id = it->second;
                match_len = len;
                break;
            }
        }

        if (match_id < 0) {
            return {{unk_id_, token.start, token.end}};
        }

        pieces.push_back(Piece{
            match_id,
            current_start,
            current_start + static_cast<int>(match_len),
        });
        current.erase(0, match_len);
        current_start += static_cast<int>(match_len);
        is_first_piece = false;
    }

    return pieces;
}

EncodedSample BertWordPieceTokenizer::encode(const std::string& text) const {
    EncodedSample sample;
    sample.input_ids.push_back(cls_id_);
    sample.attention_mask.push_back(1.0f);
    sample.label_mask.push_back(0);

    const int body_limit = max_length_ - 2;
    int used_body_tokens = 0;
    for (const auto& token : basic_tokenize(text)) {
        const auto pieces = word_piece(token);
        bool first_piece_kept = false;
        size_t offset_index = 0;
        for (const auto& piece : pieces) {
            if (used_body_tokens >= body_limit) {
                break;
            }
            sample.input_ids.push_back(piece.id);
            sample.attention_mask.push_back(1.0f);
            if (!first_piece_kept) {
                sample.label_mask.push_back(1);
                sample.offset_mapping.push_back(Span{piece.start, piece.end});
                first_piece_kept = true;
                offset_index = sample.offset_mapping.size() - 1;
            } else {
                sample.label_mask.push_back(0);
                sample.offset_mapping[offset_index].end = piece.end;
            }
            ++used_body_tokens;
        }
        if (used_body_tokens >= body_limit) {
            break;
        }
    }

    sample.input_ids.push_back(sep_id_);
    sample.attention_mask.push_back(1.0f);
    sample.label_mask.push_back(0);
    sample.seq_len = static_cast<int>(sample.input_ids.size());
    return sample;
}

EncodedBatch BertWordPieceTokenizer::pack_batch(
    const std::vector<EncodedSample>& samples,
    int target_length) const {
    if (samples.empty()) {
        return {};
    }
    if (target_length <= 0) {
        throw std::runtime_error("target_length must be positive");
    }
    if (target_length > max_length_) {
        throw std::runtime_error("target_length exceeds tokenizer max_length");
    }

    EncodedBatch batch;
    batch.batch = static_cast<int>(samples.size());
    batch.seq_len = target_length;
    batch.input_ids.reserve(static_cast<size_t>(batch.batch) * batch.seq_len);
    batch.attention_mask.reserve(static_cast<size_t>(batch.batch) * batch.seq_len);
    batch.label_mask.reserve(samples.size());
    batch.offset_mapping.reserve(samples.size());

    for (const auto& sample : samples) {
        if (sample.seq_len > target_length) {
            throw std::runtime_error("sample seq_len exceeds target_length");
        }
        auto ids = sample.input_ids;
        auto mask = sample.attention_mask;
        auto label_mask = sample.label_mask;
        ids.insert(ids.end(), batch.seq_len - static_cast<int>(ids.size()), pad_id_);
        mask.insert(mask.end(), batch.seq_len - static_cast<int>(mask.size()), 0.0f);
        label_mask.insert(label_mask.end(), batch.seq_len - static_cast<int>(label_mask.size()), 0);
        batch.input_ids.insert(batch.input_ids.end(), ids.begin(), ids.end());
        batch.attention_mask.insert(batch.attention_mask.end(), mask.begin(), mask.end());
        batch.label_mask.push_back(std::move(label_mask));
        batch.offset_mapping.push_back(sample.offset_mapping);
    }

    return batch;
}

std::vector<Chunk> decode_bioes(
    const std::string& text,
    const std::vector<std::string>& labels,
    const std::vector<Span>& offsets) {
    if (labels.size() != offsets.size()) {
        throw std::runtime_error("labels and offsets must have the same length");
    }

    std::vector<Chunk> chunks;
    Chunk current;
    bool has_current = false;

    for (size_t i = 0; i < labels.size(); ++i) {
        const auto& label = labels[i];
        if (label.empty()) {
            continue;
        }
        const char prefix = label[0];
        const auto& offset = offsets[i];

        if (prefix == 'B' || prefix == 'S') {
            if (has_current) {
                current.span = utf8_substr_by_char_range(text, current.start, current.end);
                chunks.push_back(current);
            }
            current = Chunk{label.size() > 2 ? label.substr(2) : "", offset.start, offset.end, ""};
            has_current = true;
        } else if ((prefix == 'I' || prefix == 'E') && !has_current) {
            current = Chunk{label.size() > 2 ? label.substr(2) : "", offset.start, offset.end, ""};
            has_current = true;
        }

        if ((prefix == 'I' || prefix == 'E' || prefix == 'S') && has_current) {
            current.end = offset.end;
        }

        if ((prefix == 'E' || prefix == 'S') && has_current) {
            current.span = utf8_substr_by_char_range(text, current.start, current.end);
            chunks.push_back(current);
            current = Chunk{};
            has_current = false;
        }
    }

    if (has_current) {
        current.span = utf8_substr_by_char_range(text, current.start, current.end);
        chunks.push_back(current);
    }

    return chunks;
}

}  // namespace mgeo
