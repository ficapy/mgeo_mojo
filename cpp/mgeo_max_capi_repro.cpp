#include "mgeo_tokenizer.hpp"

#include "max/c/common.h"
#include "max/c/context.h"
#include "max/c/device.h"
#include "max/c/model.h"
#include "max/c/tensor.h"
#include "max/c/types.h"
#include "max/c/weights.h"

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>
#include <vector>

namespace {

using mgeo::BertWordPieceTokenizer;
using mgeo::Chunk;
using mgeo::EncodedBatch;
using mgeo::EncodedSample;

struct Options {
    std::string text;
    std::string model_dir = "model";
    std::string mef_path = "weights/mgeo.gpu.mef";
    std::string weights_manifest_path = "weights/mgeo.registry.tsv";
    std::string weights_data_path = "weights/mgeo.registry.bin";
    std::string device = "gpu";
    int max_length = 128;
};

class MemoryMappedFile {
public:
    explicit MemoryMappedFile(const std::string& path)
        : path_(path) {
        fd_ = open(path.c_str(), O_RDONLY);
        if (fd_ < 0) {
            throw std::runtime_error(
                "unable to open file: " + path + ": " + std::strerror(errno)
            );
        }
        struct stat st {};
        if (fstat(fd_, &st) != 0) {
            const int err = errno;
            close(fd_);
            fd_ = -1;
            throw std::runtime_error(
                "unable to stat file: " + path + ": " + std::strerror(err)
            );
        }
        size_ = static_cast<size_t>(st.st_size);
        if (size_ == 0) {
            close(fd_);
            fd_ = -1;
            throw std::runtime_error("file is empty: " + path);
        }
        data_ = mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0);
        if (data_ == MAP_FAILED) {
            const int err = errno;
            data_ = nullptr;
            close(fd_);
            fd_ = -1;
            throw std::runtime_error(
                "unable to memory-map file: " + path + ": " + std::strerror(err)
            );
        }
    }

    MemoryMappedFile(const MemoryMappedFile&) = delete;
    MemoryMappedFile& operator=(const MemoryMappedFile&) = delete;

    MemoryMappedFile(MemoryMappedFile&& other) noexcept
        : path_(std::move(other.path_)),
          fd_(other.fd_),
          data_(other.data_),
          size_(other.size_) {
        other.fd_ = -1;
        other.data_ = nullptr;
        other.size_ = 0;
    }

    MemoryMappedFile& operator=(MemoryMappedFile&& other) noexcept {
        if (this != &other) {
            close_mapping();
            path_ = std::move(other.path_);
            fd_ = other.fd_;
            data_ = other.data_;
            size_ = other.size_;
            other.fd_ = -1;
            other.data_ = nullptr;
            other.size_ = 0;
        }
        return *this;
    }

    ~MemoryMappedFile() { close_mapping(); }

    const std::byte* bytes() const {
        return static_cast<const std::byte*>(data_);
    }

    size_t size() const { return size_; }

private:
    void close_mapping() {
        if (data_ != nullptr) {
            munmap(data_, size_);
            data_ = nullptr;
        }
        if (fd_ >= 0) {
            close(fd_);
            fd_ = -1;
        }
        size_ = 0;
    }

    std::string path_;
    int fd_ = -1;
    void* data_ = nullptr;
    size_t size_ = 0;
};

class ExternalWeights {
public:
    ExternalWeights(const std::string& manifest_path, const std::string& data_path)
        : data_file_(data_path) {
        std::ifstream manifest(manifest_path);
        if (!manifest) {
            throw std::runtime_error("unable to open weights manifest: " + manifest_path);
        }

        std::string line;
        if (!std::getline(manifest, line) || line != "mgeo-registry-v1") {
            throw std::runtime_error(
                "unexpected weights manifest header in " + manifest_path
            );
        }

        std::vector<size_t> offsets;
        while (std::getline(manifest, line)) {
            if (line.empty()) {
                continue;
            }
            std::istringstream iss(line);
            std::string name;
            std::string offset_text;
            std::string size_text;
            if (!std::getline(iss, name, '\t') ||
                !std::getline(iss, offset_text, '\t') ||
                !std::getline(iss, size_text, '\t')) {
                throw std::runtime_error("malformed weights manifest line: " + line);
            }
            const size_t offset = static_cast<size_t>(std::stoull(offset_text));
            const size_t size = static_cast<size_t>(std::stoull(size_text));
            if (offset + size > data_file_.size()) {
                throw std::runtime_error(
                    "weights manifest range exceeds weights data file for " + name
                );
            }
            names_.push_back(name);
            offsets.push_back(offset);
        }

        if (names_.empty()) {
            throw std::runtime_error("weights manifest contains no tensors");
        }

        name_ptrs_.reserve(names_.size());
        data_ptrs_.reserve(names_.size());
        for (size_t index = 0; index < names_.size(); ++index) {
            name_ptrs_.push_back(names_[index].c_str());
            data_ptrs_.push_back(
                static_cast<const void*>(data_file_.bytes() + offsets[index])
            );
        }
    }

    const char** names_data() { return name_ptrs_.data(); }
    const void** pointers_data() { return data_ptrs_.data(); }
    size_t size() const { return names_.size(); }

private:
    MemoryMappedFile data_file_;
    std::vector<std::string> names_;
    std::vector<const char*> name_ptrs_;
    std::vector<const void*> data_ptrs_;
};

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

std::string json_quote(const std::string& text) {
    return "\"" + json_escape(text) + "\"";
}

std::vector<std::string> load_nonempty_lines(const std::string& path) {
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("unable to open file: " + path);
    }
    std::vector<std::string> lines;
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (!line.empty()) {
            lines.push_back(line);
        }
    }
    return lines;
}

std::string chunks_to_json_array(const std::vector<Chunk>& chunks) {
    std::ostringstream oss;
    oss << "[";
    for (size_t index = 0; index < chunks.size(); ++index) {
        const auto& chunk = chunks[index];
        if (index != 0) {
            oss << ",";
        }
        oss << "{\"type\":" << json_quote(chunk.type)
            << ",\"start\":" << chunk.start
            << ",\"end\":" << chunk.end
            << ",\"span\":" << json_quote(chunk.span)
            << "}";
    }
    oss << "]";
    return oss.str();
}

class MaxModelRunner {
public:
    MaxModelRunner(
        const std::string& mef_path,
        const std::string& weights_manifest_path,
        const std::string& weights_data_path,
        const std::string& device_name)
        : requested_device_(device_name) {
        status_ = M_newStatus();
        runtime_config_ = M_newRuntimeConfig();
        if (runtime_config_ == nullptr) {
            throw std::runtime_error("failed to create MAX runtime config");
        }

        host_ = M_newDevice(M_HOST, 0, status_);
        check_status("creating host device");
        M_runtimeConfigAddDevice(runtime_config_, host_);

        accelerator_count_ = M_getAcceleratorCount();
        if (device_name == "gpu") {
            if (accelerator_count_ == 0) {
                throw std::runtime_error("GPU requested but no accelerator is available");
            }
            accelerator_ = M_newDevice(M_ACCELERATOR, 0, status_);
            check_status("creating accelerator device");
            M_runtimeConfigAddDevice(runtime_config_, accelerator_);
            exec_device_ = accelerator_;
            resolved_device_ = "gpu";
        } else if (device_name == "auto") {
            if (accelerator_count_ > 0) {
                accelerator_ = M_newDevice(M_ACCELERATOR, 0, status_);
                check_status("creating accelerator device");
                M_runtimeConfigAddDevice(runtime_config_, accelerator_);
                exec_device_ = accelerator_;
                resolved_device_ = "gpu";
            } else {
                exec_device_ = host_;
                resolved_device_ = "cpu";
            }
        } else if (device_name == "cpu") {
            exec_device_ = host_;
            resolved_device_ = "cpu";
        } else {
            throw std::runtime_error("unsupported device: " + device_name);
        }

        context_ = M_newRuntimeContext(runtime_config_, status_);
        check_status("creating runtime context");

        compile_config_ = M_newCompileConfig();
        if (compile_config_ == nullptr) {
            throw std::runtime_error("failed to create MAX compile config");
        }
        M_setModelPath(compile_config_, mef_path.c_str());
        compiled_model_ = M_compileModelSync(context_, &compile_config_, status_);
        check_status("loading MEF");

        external_weights_.emplace(weights_manifest_path, weights_data_path);
        weights_registry_ = M_newWeightsRegistry(
            external_weights_->names_data(),
            external_weights_->pointers_data(),
            external_weights_->size(),
            status_);
        check_status("creating weights registry");

        model_ = M_initModel(context_, compiled_model_, weights_registry_, status_);
        check_status("initializing model");
    }

    ~MaxModelRunner() {
        if (model_ != nullptr) {
            M_freeModel(model_);
        }
        if (weights_registry_ != nullptr) {
            M_freeWeightsRegistry(weights_registry_);
        }
        if (compiled_model_ != nullptr) {
            M_freeCompiledModel(compiled_model_);
        }
        if (compile_config_ != nullptr) {
            M_freeCompileConfig(compile_config_);
        }
        if (context_ != nullptr) {
            M_freeRuntimeContext(context_);
        }
        if (accelerator_ != nullptr) {
            M_freeDevice(accelerator_);
        }
        if (host_ != nullptr) {
            M_freeDevice(host_);
        }
        if (runtime_config_ != nullptr) {
            M_freeRuntimeConfig(runtime_config_);
        }
        if (status_ != nullptr) {
            M_freeStatus(status_);
        }
    }

    int accelerator_count() const { return accelerator_count_; }

    const std::string& resolved_device() const { return resolved_device_; }

    std::vector<Chunk> run_single_text(
        const std::string& text,
        const BertWordPieceTokenizer& tokenizer,
        const std::vector<std::string>& labels) {
        const EncodedSample sample = tokenizer.encode(text);
        const EncodedBatch batch = tokenizer.pack_batch({sample}, sample.seq_len);

        const int64_t shape[2] = {
            static_cast<int64_t>(batch.batch),
            static_cast<int64_t>(batch.seq_len),
        };

        M_TensorSpec* input_ids_spec =
            M_newTensorSpec(shape, 2, M_INT64, "input0", exec_device_);
        M_TensorSpec* attention_mask_spec =
            M_newTensorSpec(shape, 2, M_FLOAT32, "input1", exec_device_);
        M_AsyncTensorMap* inputs = M_newAsyncTensorMap(context_);
        M_borrowTensorInto(
            inputs,
            const_cast<int64_t*>(batch.input_ids.data()),
            input_ids_spec,
            status_);
        check_status("borrowing input_ids");
        M_borrowTensorInto(
            inputs,
            const_cast<float*>(batch.attention_mask.data()),
            attention_mask_spec,
            status_);
        check_status("borrowing attention_mask");

        M_AsyncTensorMap* outputs =
            M_executeModelSync(context_, model_, inputs, status_);
        check_status("executing model");

        M_AsyncTensor* output_tensor = M_getTensorByNameFrom(outputs, "output0", status_);
        check_status("getting output tensor");

        M_AsyncTensor* host_output_tensor = output_tensor;
        if (exec_device_ != host_) {
            host_output_tensor = M_copyTensorToDevice(output_tensor, host_, status_);
            check_status("copying output tensor to host");
        }

        const auto* output_data =
            static_cast<const float*>(M_getTensorData(host_output_tensor));
        if (output_data == nullptr) {
            throw std::runtime_error("output tensor data is null");
        }

        const size_t num_elements = M_getTensorNumElements(host_output_tensor);
        const size_t batch_elements =
            static_cast<size_t>(batch.batch) * static_cast<size_t>(batch.seq_len);
        if (batch_elements == 0 || num_elements % batch_elements != 0) {
            throw std::runtime_error("unexpected output tensor shape");
        }

        const size_t num_labels = num_elements / batch_elements;
        if (num_labels != labels.size()) {
            throw std::runtime_error("output label dimension does not match labels.txt");
        }

        std::vector<std::string> predicted_labels;
        predicted_labels.reserve(batch.offset_mapping[0].size());
        for (int token_index = 0; token_index < batch.seq_len; ++token_index) {
            if (batch.label_mask[0][token_index] == 0) {
                continue;
            }
            const size_t base = static_cast<size_t>(token_index) * num_labels;
            size_t best_index = 0;
            float best_value = output_data[base];
            for (size_t label_index = 1; label_index < num_labels; ++label_index) {
                const float value = output_data[base + label_index];
                if (value > best_value) {
                    best_value = value;
                    best_index = label_index;
                }
            }
            predicted_labels.push_back(labels[best_index]);
        }

        std::vector<Chunk> chunks =
            mgeo::decode_bioes(text, predicted_labels, batch.offset_mapping[0]);

        if (exec_device_ != host_) {
            M_freeTensor(host_output_tensor);
        }
        M_freeTensor(output_tensor);
        M_freeAsyncTensorMap(outputs);
        M_freeAsyncTensorMap(inputs);
        M_freeTensorSpec(input_ids_spec);
        M_freeTensorSpec(attention_mask_spec);

        return chunks;
    }

private:
    void check_status(const char* step) const {
        if (M_isError(status_)) {
            throw std::runtime_error(std::string(step) + ": " + M_getError(status_));
        }
    }

    M_Status* status_ = nullptr;
    M_RuntimeConfig* runtime_config_ = nullptr;
    M_RuntimeContext* context_ = nullptr;
    M_Device* host_ = nullptr;
    M_Device* accelerator_ = nullptr;
    M_Device* exec_device_ = nullptr;
    M_CompileConfig* compile_config_ = nullptr;
    M_AsyncCompiledModel* compiled_model_ = nullptr;
    M_AsyncModel* model_ = nullptr;
    M_WeightsRegistry* weights_registry_ = nullptr;
    std::optional<ExternalWeights> external_weights_;
    int accelerator_count_ = 0;
    std::string requested_device_;
    std::string resolved_device_;
};

Options parse_args(int argc, char** argv) {
    Options options;
    for (int index = 1; index < argc; ++index) {
        const std::string arg = argv[index];
        const auto require_value = [&](const char* name) -> std::string {
            if (index + 1 >= argc) {
                throw std::runtime_error(std::string("missing value for ") + name);
            }
            return argv[++index];
        };

        if (arg == "--text") {
            options.text = require_value("--text");
        } else if (arg == "--model-dir") {
            options.model_dir = require_value("--model-dir");
        } else if (arg == "--mef") {
            options.mef_path = require_value("--mef");
        } else if (arg == "--weights-manifest") {
            options.weights_manifest_path = require_value("--weights-manifest");
        } else if (arg == "--weights-data") {
            options.weights_data_path = require_value("--weights-data");
        } else if (arg == "--device") {
            options.device = require_value("--device");
        } else if (arg == "--max-length") {
            options.max_length = std::stoi(require_value("--max-length"));
        } else if (arg == "--help" || arg == "-h") {
            std::cout
                << "Usage: mgeo_max_capi_repro --text TEXT [options]\n"
                << "  --model-dir DIR\n"
                << "  --mef PATH\n"
                << "  --weights-manifest PATH\n"
                << "  --weights-data PATH\n"
                << "  --device auto|cpu|gpu\n"
                << "  --max-length N\n";
            std::exit(0);
        } else {
            throw std::runtime_error("unknown argument: " + arg);
        }
    }
    if (options.text.empty()) {
        if (const char* env_text = std::getenv("MGO_TEXT"); env_text != nullptr && env_text[0] != '\0') {
            options.text = env_text;
        } else if (const char* fallback_text = std::getenv("TEXT"); fallback_text != nullptr && fallback_text[0] != '\0') {
            options.text = fallback_text;
        }
    }
    if (options.text.empty()) {
        throw std::runtime_error("missing input text; pass --text or set MGO_TEXT");
    }
    return options;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Options options = parse_args(argc, argv);
        const std::vector<std::string> labels =
            load_nonempty_lines(options.model_dir + "/labels.txt");
        const BertWordPieceTokenizer tokenizer(
            options.model_dir + "/vocab.txt",
            options.max_length);
        MaxModelRunner runner(
            options.mef_path,
            options.weights_manifest_path,
            options.weights_data_path,
            options.device);
        const std::vector<Chunk> chunks =
            runner.run_single_text(options.text, tokenizer, labels);

        std::cout << "{"
                  << "\"accelerator_count\":" << runner.accelerator_count()
                  << ",\"requested_device\":" << json_quote(options.device)
                  << ",\"resolved_device\":" << json_quote(runner.resolved_device())
                  << ",\"text\":" << json_quote(options.text)
                  << ",\"output\":" << chunks_to_json_array(chunks)
                  << "}\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
