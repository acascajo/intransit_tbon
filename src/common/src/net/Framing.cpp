#include "tbon/net/Framing.hpp"

#include <utility>

namespace tbon {
namespace framing {
namespace {

bool set_err(std::string* error, std::string msg) {
    if (error) *error = std::move(msg);
    return false;
}

uint32_t read_be32(const char* p) {
    return (static_cast<uint32_t>(static_cast<uint8_t>(p[0])) << 24) |
           (static_cast<uint32_t>(static_cast<uint8_t>(p[1])) << 16) |
           (static_cast<uint32_t>(static_cast<uint8_t>(p[2])) <<  8) |
            static_cast<uint32_t>(static_cast<uint8_t>(p[3]));
}

std::string to_hex2(uint8_t v) {
    static constexpr char kHex[] = "0123456789abcdef";
    return std::string("0x") + kHex[(v >> 4) & 0xF] + kHex[v & 0xF];
}

constexpr std::size_t kCompactThreshold = 64 * 1024;

} // namespace


bool to_msg_type(uint8_t raw, MsgType& out) {
    switch (static_cast<MsgType>(raw)) {
        case MsgType::LEAF_SAMPLE:
        case MsgType::SUMMARY:
        case MsgType::ALERT:
        case MsgType::MODEL_UPDATE:
        case MsgType::HELLO:
        case MsgType::MODEL_REQUEST:
            out = static_cast<MsgType>(raw);
            return true;
    }
    return false;
}

const char* name(MsgType type) {
    switch (type) {
        case MsgType::LEAF_SAMPLE:  return "LEAF_SAMPLE";
        case MsgType::SUMMARY:      return "SUMMARY";
        case MsgType::ALERT:        return "ALERT";
        case MsgType::MODEL_UPDATE: return "MODEL_UPDATE";
        case MsgType::HELLO:         return "HELLO";
        case MsgType::MODEL_REQUEST: return "MODEL_REQUEST";
    }
    return "UNKNOWN";
}


bool encode(MsgType type, std::string_view payload, uint32_t max_message_bytes,
            std::string& out, std::string* error) {
    if (payload.size() > max_message_bytes) {
        return set_err(error, "message of " + std::to_string(payload.size()) +
                              " bytes exceeds the " + std::to_string(max_message_bytes) +
                              "-byte limit");
    }

    const uint32_t len = static_cast<uint32_t>(payload.size());
    out.reserve(out.size() + kHeaderSize + payload.size());
    out.push_back(static_cast<char>((len >> 24) & 0xFF));
    out.push_back(static_cast<char>((len >> 16) & 0xFF));
    out.push_back(static_cast<char>((len >>  8) & 0xFF));
    out.push_back(static_cast<char>( len        & 0xFF));
    out.push_back(static_cast<char>(static_cast<uint8_t>(type)));
    out.append(payload.data(), payload.size());
    return true;
}


Decoder::Decoder(uint32_t max_message_bytes)
    : max_message_bytes_(max_message_bytes) {}

void Decoder::append(const char* data, std::size_t len) {
    if (len == 0) return;
    buf_.insert(buf_.end(), data, data + len);
}

Decoded Decoder::next(Frame& out, std::string* error) {
    if (fatal_) {
        set_err(error, "decoder is in a failed state");
        return Decoded::Fatal;
    }

    const std::size_t available = buf_.size() - read_pos_;
    if (available < kHeaderSize) return Decoded::NeedMore;

    const char* header = buf_.data() + read_pos_;
    const uint32_t len = read_be32(header);
    const uint8_t  raw_type = static_cast<uint8_t>(header[4]);

   
    if (len > max_message_bytes_) {
        fatal_ = true;
        set_err(error, "message of " + std::to_string(len) + " bytes exceeds the " +
                       std::to_string(max_message_bytes_) + "-byte limit");
        return Decoded::Fatal;
    }

    if (available < kHeaderSize + len) return Decoded::NeedMore;

    MsgType type;
    const bool known = to_msg_type(raw_type, type);

   
    if (known) {
        out.type = type;
        if (len == 0) out.payload.clear();
        else          out.payload.assign(buf_.data() + read_pos_ + kHeaderSize, len);
    }

    read_pos_ += kHeaderSize + len;
    compact();

   
    if (!known) {
        set_err(error, "unknown message type " + to_hex2(raw_type) + ", " +
                       std::to_string(len) + " bytes discarded");
        return Decoded::Skipped;
    }

    return Decoded::Frame;
}

bool Decoder::has_partial_message() const {
    return buffered_bytes() > 0;
}

std::size_t Decoder::buffered_bytes() const {
    return buf_.size() - read_pos_;
}

void Decoder::reset() {
    buf_.clear();
    read_pos_ = 0;
    fatal_    = false;
}

void Decoder::compact() {
    if (read_pos_ == buf_.size()) {
        buf_.clear();
        read_pos_ = 0;
        return;
    }
    if (read_pos_ >= kCompactThreshold) {
        buf_.erase(buf_.begin(), buf_.begin() + static_cast<std::ptrdiff_t>(read_pos_));
        read_pos_ = 0;
    }
}

} // namespace framing
} // namespace tbon
