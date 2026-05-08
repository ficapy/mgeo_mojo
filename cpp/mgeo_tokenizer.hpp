#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace mgeo {

struct Span {
    int start = 0;
    int end = 0;
};

struct Chunk {
    std::string type;
    int start = 0;
    int end = 0;
    std::string span;
};

struct EncodedSample {
    std::vector<int64_t> input_ids;
    std::vector<float> attention_mask;
    std::vector<uint8_t> label_mask;
    std::vector<Span> offset_mapping;
    int seq_len = 0;
};

struct EncodedBatch {
    std::vector<int64_t> input_ids;
    std::vector<float> attention_mask;
    std::vector<std::vector<uint8_t>> label_mask;
    std::vector<std::vector<Span>> offset_mapping;
    int batch = 0;
    int seq_len = 0;
};

class BertWordPieceTokenizer {
public:
    BertWordPieceTokenizer(const std::string& vocab_path, int max_length = 128);

    EncodedSample encode(const std::string& text) const;
    EncodedBatch pack_batch(
        const std::vector<EncodedSample>& samples,
        int target_length) const;
    int max_length() const { return max_length_; }

private:
    struct BasicToken {
        std::string text;
        int start = 0;
        int end = 0;
        bool ascii_word = false;
    };

    struct Piece {
        int64_t id = 0;
        int start = 0;
        int end = 0;
    };

    std::vector<BasicToken> basic_tokenize(const std::string& text) const;
    std::vector<Piece> word_piece(const BasicToken& token) const;
    static int utf8_char_len(unsigned char c);

    std::unordered_map<std::string, int64_t> vocab_;
    int max_length_ = 128;
    int64_t cls_id_ = -1;
    int64_t sep_id_ = -1;
    int64_t pad_id_ = -1;
    int64_t unk_id_ = -1;
};

std::vector<Chunk> decode_bioes(
    const std::string& text,
    const std::vector<std::string>& labels,
    const std::vector<Span>& offsets);

}  // namespace mgeo

